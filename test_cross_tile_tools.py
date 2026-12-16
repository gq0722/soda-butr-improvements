"""Self-contained unit & integration tests for cross-tile geometry, YOLO11s alignment, RFS, and diagnostics."""
from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cross_tile_geometry import (
    apply_group_and_nms,
    geometry_controls,
    prepare_pairs,
)
from diagnose_predictions import diagnose_run_predictions, export_coco_predictions, gt_tile_visibility
from soda_rfs_recipe import clip_gt_with_visibility, visible_edge_l1_loss
from yolo11_soda import (
    build_train_list,
    clip_boxes_for_tile,
    evaluate_predictions_from_tiles,
    normalize_eval_device,
    prepare_reusing_tiles,
)


def test_pairing_common_region_and_mutual_best() -> None:
    # Two overlapping tiles: (0,0) and (650,0) on a 1450x800 image. Common x in [650, 800].
    # Detection outside common region (center x=620) must NOT pair even if IoU >= 0.35.
    t0 = torch.tensor(
        [
            [600.0, 100.0, 640.0, 140.0, 0.90, 4.0],  # center x=620 (outside common)
            [700.0, 200.0, 750.0, 250.0, 0.85, 4.0],  # inside common, clipped at x=800? no, 750<800
            [775.0, 300.0, 799.5, 340.0, 0.92, 5.0],  # clipped on right edge of tile 0 (d_right=0.5 <= 1)
        ]
    )
    t1 = torch.tensor(
        [
            [620.0, 100.0, 655.0, 140.0, 0.80, 4.0],  # center x=637.5 (outside common)
            [701.0, 200.0, 751.0, 250.0, 0.70, 4.0],  # mutual best match with t0[1]
            [775.0, 300.0, 815.0, 340.0, 0.75, 5.0],  # center x=795 in common; IoU with t0[2] = 24.5/40 = 0.6125 >= 0.35
        ]
    )
    coords = [(0, 0), (650, 0)]
    pairs = prepare_pairs([t0, t1], coords, tile_size=800, min_score=0.02, min_pair_iou=0.35)
    assert len(pairs) == 2, f"Expected 2 pairs, got {len(pairs)}"

    rows = torch.cat([t0, t1], dim=0)
    boxes = geometry_controls(rows, pairs, width=1450, height=800, sweep=True, tile_size=800)

    # Find pair for class 5 (clipped in tile 0 right edge at x=800)
    pair_cls = rows[pairs[:, 0], 5]
    idx5 = int((pair_cls == 5).nonzero()[0])
    # Rule V must take right edge (815.0) from tile 1, and average the other 3 edges (775, 300, 340)
    assert torch.allclose(boxes["V"][idx5], torch.tensor([775.0, 300.0, 815.0, 340.0]), atol=1e-4)
    # Rule P keeps high-score box [775, 300, 799.5, 340] except replacing truncated right edge with 815.0
    assert torch.allclose(boxes["P"][idx5], torch.tensor([775.0, 300.0, 815.0, 340.0]), atol=1e-4)
    # Rule S should weight tile 1 heavily on right edge (d1_right=0.5, d2_right=800+650-815=635)
    assert boxes["S"][idx5, 2] > 812.0


def test_per_class_100_cap_and_yolo_alignment() -> None:
    # Build >100 detections in class 0 and 10 detections in class 4; per-class cap must keep 100 of class 0 AND all 10 of class 4.
    c0 = torch.tensor([[i * 12.0, 10.0, i * 12.0 + 8.0, 18.0, 0.9 - i * 0.001, 0.0] for i in range(110)])
    c4 = torch.tensor([[i * 12.0, 50.0, i * 12.0 + 8.0, 58.0, 0.2 - i * 0.001, 4.0] for i in range(10)])
    t0 = torch.cat([c0, c4], dim=0)
    res = evaluate_predictions_from_tiles([t0], [(0, 0)], width=1600, height=800)
    cls0_kept = [x for x in res["A"] if x["category_id"] == 1]
    cls4_kept = [x for x in res["A"] if x["category_id"] == 5]
    assert len(cls0_kept) == 100, f"Expected 100 class-0 dets, got {len(cls0_kept)}"
    assert len(cls4_kept) == 10, f"Expected all 10 class-4 dets, got {len(cls4_kept)}"


def test_sliver_clipping_and_visible_edge_loss() -> None:
    # Box [798, 100, 838, 140] (40x40): in tile (0,0) only 2x40 (5% area) is visible -> dropped with min_retained_ratio=0.25
    # Box [770, 100, 810, 140] (40x40): in tile (0,0) 30x40 (75% area) is visible -> kept, with right edge masked False!
    gt = torch.tensor([[798.0, 100.0, 838.0, 140.0], [770.0, 100.0, 810.0, 140.0]])
    local, vis_mask, keep = clip_gt_with_visibility(
        gt, tile_x=0, tile_y=0, tile_size=800, img_w=1450, img_h=800, min_retained_ratio=0.25, min_side_px=2.0
    )
    assert keep.tolist() == [False, True]
    assert vis_mask[0].tolist() == [True, True, False, True]

    # Visible-edge loss must ignore error on the truncated right edge (index 2)!
    pred = local.clone().requires_grad_(True)
    pred_shifted = pred + torch.tensor([[0.0, 0.0, 10.0, 0.0]])
    loss = visible_edge_l1_loss(pred_shifted, local, vis_mask)
    assert float(loss.item()) == 0.0, f"Expected zero loss when only truncated edge differs, got {loss.item()}"

    # YOLO sliver helper consistency check
    lines = clip_boxes_for_tile(
        np.array([[798.0, 100.0, 838.0, 140.0, 4.0], [770.0, 100.0, 810.0, 140.0, 4.0]]),
        x=0,
        y=0,
        tile_size=800,
        min_retained_ratio=0.25,
        min_box_px=2.0,
    )
    assert len(lines) == 1


def test_diagnostics_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        img_zip = root / "Images.zip"
        lbl_zip = root / "labels.zip"
        run_dir = root / "run"
        (run_dir / "predictions").mkdir(parents=True)

        w, h = 1450, 800
        # Write tiny valid JPEG
        im_path = root / "00001.jpg"
        Image.new("RGB", (w, h)).save(im_path)
        with zipfile.ZipFile(img_zip, "w") as iz:
            iz.write(im_path, arcname="00001.jpg")
        with zipfile.ZipFile(lbl_zip, "w") as lz:
            # 1 object at x=[780, 820], y=[100, 140] -> straddles tile 0/1; 1 missed object at x=[100, 110], y=[100, 110]
            cx1, cy1, bw1, bh1 = 800 / w, 120 / h, 40 / w, 40 / h
            cx2, cy2, bw2, bh2 = 105 / w, 105 / h, 10 / w, 10 / h
            lz.writestr("labels/val/00001.txt", f"4 {cx1} {cy1} {bw1} {bh1}\n2 {cx2} {cy2} {bw2} {bh2}\n")

        rec = {
            "image": "00001",
            "A": [{"image_id": 1, "category_id": 5, "bbox": [780.0, 100.0, 20.0, 40.0], "score": 0.9}],  # IoU=0.50
            "V": [{"image_id": 1, "category_id": 5, "bbox": [780.0, 100.0, 40.0, 40.0], "score": 0.9}],  # IoU=1.00
        }
        (run_dir / "predictions" / "00001.json").write_text(json.dumps(rec))
        report = diagnose_run_predictions(run_dir, lbl_zip, img_zip, split="val", baseline_group="A", compare_group="V")
        assert report["strata"]["all"]["gt"] == 2
        assert report["strata"]["all"]["hit75_base"] == 0
        assert report["strata"]["all"]["hit75_cmp"] == 1
        assert report["per_class_recall"]["bicycle"]["hit50"] == 0
        exported = export_coco_predictions(run_dir, groups=("A", "V"))
        assert len(exported) == 2 and (run_dir / "coco_predictions_V.json").exists()


def test_rfs_train_list() -> None:
    tile_paths = {"00001": ["./images/train/00001_0_0.jpg"], "00002": ["./images/train/00002_0_0.jpg"]}
    rfs_file = Path("configs/rfs_train_t025.json")
    if rfs_file.exists():
        lines = build_train_list(tile_paths, rfs_file, seed=41)
        assert len(lines) >= 2


def test_p2_yaml_and_reuse_cache() -> None:
    import argparse
    import yaml

    cfg = yaml.safe_load(Path("configs/models/yolo11s-p2-soda.yaml").read_text(encoding="utf-8"))
    assert cfg["nc"] == 9
    assert len(cfg["backbone"]) == 11
    assert cfg["head"][-1] == [[19, 22, 25], 1, "Detect", ["nc"]]
    assert normalize_eval_device("0,1") == "0"
    assert normalize_eval_device("cuda:0") == "cuda:0"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        old_tiles = root / "old_cache" / "tiles"
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            (old_tiles / sub).mkdir(parents=True)
        Image.new("RGB", (800, 800)).save(old_tiles / "images" / "train" / "00001_0_0.jpg")
        (old_tiles / "train_meta.json").write_text(
            json.dumps({"00001": {"width": 1450, "height": 800, "tiles": [["00001_0_0", 0, 0]]}}),
            encoding="utf-8",
        )
        (old_tiles / "val_meta.json").write_text(json.dumps({}), encoding="utf-8")
        lbl_zip = root / "labels.zip"
        with zipfile.ZipFile(lbl_zip, "w") as lz:
            # 1 sliver (2px inside x=0..800 -> dropped) + 1 full box (kept)
            lz.writestr(
                "labels/train/00001.txt",
                f"4 {818/1450} {120/800} {40/1450} {40/800}\n5 {200/1450} {200/800} {30/1450} {30/800}\n",
            )
        new_cache = root / "new_cache"
        args = argparse.Namespace(
            reuse_images_from=str(root / "old_cache"),
            cache=str(new_cache),
            labels=str(lbl_zip),
            max_train=0,
            min_retained_ratio=0.25,
            min_box_px=2.0,
        )
        tr_paths = prepare_reusing_tiles(args)
        assert tr_paths == {"00001": ["./images/train/00001_0_0.jpg"]}
        lbl_lines = (new_cache / "tiles" / "labels" / "train" / "00001_0_0.txt").read_text().strip().splitlines()
        assert len(lbl_lines) == 1 and lbl_lines[0].startswith("5 ")


def test_fbrt_yaml_schema() -> None:
    import yaml

    cfg = yaml.safe_load(Path("configs/models/fbrt_yolov8s_soda.yaml").read_text(encoding="utf-8"))
    assert cfg["nc"] == 9
    assert len(cfg["backbone"]) == 10
    assert cfg["head"][-1] == [[18, 21], 1, "Detect", ["nc"]]


if __name__ == "__main__":
    test_pairing_common_region_and_mutual_best()
    test_per_class_100_cap_and_yolo_alignment()
    test_sliver_clipping_and_visible_edge_loss()
    test_diagnostics_end_to_end()
    test_rfs_train_list()
    test_p2_yaml_and_reuse_cache()
    test_fbrt_yaml_schema()
    print("ALL TESTS PASSED")
