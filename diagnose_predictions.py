"""Diagnostic analyzer for SODA-D label geometry, miss stratification, and oracle ceilings."""
from __future__ import annotations

import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cross_tile_geometry import DEFAULT_CLASSES, box_iou

TILE = 800
STRIDE = 650


def tile_origins(length: int, tile_size: int = TILE, stride: int = STRIDE) -> list[int]:
    end = max(0, length - tile_size)
    return sorted(set(range(0, end, stride)) | {end})


def read_yolo_boxes(raw_text: str, width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
    raw = raw_text.strip()
    if not raw:
        return torch.empty((0, 4), dtype=torch.float32), torch.empty((0,), dtype=torch.long)
    arr = np.fromstring(raw, sep=" ").reshape(-1, 5)
    c = torch.tensor(arr[:, 0], dtype=torch.long)
    cx, cy, bw, bh = [torch.tensor(arr[:, i], dtype=torch.float32) for i in range(1, 5)]
    boxes = torch.stack(
        ((cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height),
        dim=1,
    )
    return boxes, c


def gt_tile_visibility(
    gt_xyxy: torch.Tensor, width: int, height: int, tile_size: int = TILE, stride: int = STRIDE
) -> dict[str, torch.Tensor]:
    """Compute per-GT tile coverage: how many tiles cover it, and whether any tile sees it whole."""
    n = len(gt_xyxy)
    if n == 0:
        return {
            "visible_tiles": torch.empty((0,), dtype=torch.long),
            "fully_visible_tiles": torch.empty((0,), dtype=torch.long),
            "min_edge_margin_best_tile": torch.empty((0,), dtype=torch.float32),
        }
    coords = [(x, y) for y in tile_origins(height, tile_size, stride) for x in tile_origins(width, tile_size, stride)]
    visible_count = torch.zeros(n, dtype=torch.long)
    full_count = torch.zeros(n, dtype=torch.long)
    best_margin = torch.full((n,), -1e6, dtype=torch.float32)
    worst_margin = torch.full((n,), 1e6, dtype=torch.float32)

    for x, y in coords:
        xe, ye = x + tile_size, y + tile_size
        inter_w = (torch.minimum(gt_xyxy[:, 2], torch.tensor(float(xe))) - torch.maximum(gt_xyxy[:, 0], torch.tensor(float(x)))).clamp_min(0)
        inter_h = (torch.minimum(gt_xyxy[:, 3], torch.tensor(float(ye))) - torch.maximum(gt_xyxy[:, 1], torch.tensor(float(y)))).clamp_min(0)
        vis = (inter_w > 0) & (inter_h > 0)
        visible_count += vis.long()

        # Internal clipping only (external image border is not tile truncation).
        clip_l = (gt_xyxy[:, 0] < x) & (x > 0)
        clip_t = (gt_xyxy[:, 1] < y) & (y > 0)
        clip_r = (gt_xyxy[:, 2] > xe) & (xe < width)
        clip_b = (gt_xyxy[:, 3] > ye) & (ye < height)
        full = vis & ~(clip_l | clip_t | clip_r | clip_b)
        full_count += full.long()

        margins = torch.stack(
            (
                torch.where(torch.tensor(x > 0), gt_xyxy[:, 0] - x, torch.tensor(1e4)),
                torch.where(torch.tensor(y > 0), gt_xyxy[:, 1] - y, torch.tensor(1e4)),
                torch.where(torch.tensor(xe < width), xe - gt_xyxy[:, 2], torch.tensor(1e4)),
                torch.where(torch.tensor(ye < height), ye - gt_xyxy[:, 3], torch.tensor(1e4)),
            ),
            dim=1,
        ).min(dim=1).values
        best_margin = torch.maximum(best_margin, torch.where(vis, margins, torch.tensor(-1e6)))
        worst_margin = torch.minimum(worst_margin, torch.where(vis, margins, torch.tensor(1e6)))

    return {
        "visible_tiles": visible_count,
        "fully_visible_tiles": full_count,
        "min_edge_margin_best_tile": best_margin,
        "min_edge_margin_worst_tile": worst_margin,
    }


def analyze_label_distribution(labels_zip: Path, split: str = "val", assume_wh: tuple[int, int] = (3408, 1920)) -> dict:
    """Summarize class imbalance, normalized sizes, and geometric tile straddling under a nominal WxH."""
    w_nom, h_nom = assume_wh
    cls_counts = np.zeros(len(DEFAULT_CLASSES), dtype=int)
    img_presence = np.zeros(len(DEFAULT_CLASSES), dtype=int)
    vis_summary = defaultdict(int)
    es_vis = defaultdict(int)
    areas = []
    n_imgs = 0

    with zipfile.ZipFile(labels_zip) as z:
        names = sorted(k for k in z.namelist() if k.startswith(f"labels/{split}/") and k.endswith(".txt"))
        for k in names:
            n_imgs += 1
            boxes, cls = read_yolo_boxes(z.read(k).decode(), w_nom, h_nom)
            if not len(boxes):
                continue
            for c in cls.unique().tolist():
                img_presence[c] += 1
            for c in cls.tolist():
                cls_counts[c] += 1
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            areas.extend(area.tolist())
            vis = gt_tile_visibility(boxes, w_nom, h_nom)
            multi = vis["visible_tiles"] >= 2
            always_clip = vis["fully_visible_tiles"] == 0
            any_clip = vis["min_edge_margin_worst_tile"] < 0
            es = area <= 144.0
            for idx in range(len(boxes)):
                key = f"tiles_{'ge2' if multi[idx] else '1'}_{'always_clipped' if always_clip[idx] else ('partial_clip' if any_clip[idx] else 'has_full_view')}"
                vis_summary[key] += 1
                if es[idx]:
                    es_vis[key] += 1

    return {
        "split": split,
        "images": n_imgs,
        "total_boxes": int(cls_counts.sum()),
        "nominal_wh_for_tiling": [w_nom, h_nom],
        "class_stats": {
            name: {
                "boxes": int(cls_counts[i]),
                "box_share_pct": round(float(cls_counts[i] / max(1, cls_counts.sum()) * 100), 2),
                "images_with_class": int(img_presence[i]),
                "image_freq_pct": round(float(img_presence[i] / max(1, n_imgs) * 100), 2),
            }
            for i, name in enumerate(DEFAULT_CLASSES)
        },
        "tiling_geometry_all_boxes": dict(vis_summary),
        "tiling_geometry_extremely_small_boxes": dict(es_vis),
    }


def diagnose_run_predictions(
    run_dir: Path,
    labels_zip: Path,
    images_zip: Path,
    split: str = "val",
    baseline_group: str = "A",
    compare_group: str = "V",
) -> dict:
    """Compute recall by GT visibility, per-class recall, and IoU50/IoU75 gains on saved predictions."""
    pred_files = sorted((run_dir / "predictions").glob("*.json"))
    if not pred_files:
        raise FileNotFoundError(f"No prediction JSON files in {run_dir / 'predictions'}")

    strata = defaultdict(lambda: {"gt": 0, "hit50_base": 0, "hit75_base": 0, "hit50_cmp": 0, "hit75_cmp": 0})
    per_class = defaultdict(lambda: {"gt": 0, "hit50": 0, "hit75": 0})

    with zipfile.ZipFile(images_zip) as iz, zipfile.ZipFile(labels_zip) as lz:
        for pfile in pred_files:
            rec = json.loads(pfile.read_text(encoding="utf-8"))
            name = pfile.stem
            with iz.open(f"{name}.jpg") as f, Image.open(f) as im:
                width, height = im.size
            gt_boxes, gt_cls = read_yolo_boxes(lz.read(f"labels/{split}/{name}.txt").decode(), width, height)
            if not len(gt_boxes):
                continue
            vis = gt_tile_visibility(gt_boxes, width, height)

            def hit_mask(group_name: str) -> tuple[torch.Tensor, torch.Tensor]:
                rows = rec.get(group_name) if group_name in rec else rec.get("groups", {}).get(group_name, [])
                h50 = torch.zeros(len(gt_boxes), dtype=torch.bool)
                h75 = torch.zeros(len(gt_boxes), dtype=torch.bool)
                if not rows:
                    return h50, h75
                dt_boxes = torch.tensor([[x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]] for x in rows], dtype=torch.float32)
                dt_cls = torch.tensor([x["category_id"] - 1 for x in rows], dtype=torch.long)
                for c in gt_cls.unique().tolist():
                    gi = (gt_cls == c).nonzero().flatten()
                    di = (dt_cls == c).nonzero().flatten()
                    if not len(di):
                        continue
                    max_iou = box_iou(gt_boxes[gi], dt_boxes[di]).max(1).values
                    h50[gi] = max_iou >= 0.5
                    h75[gi] = max_iou >= 0.75
                return h50, h75

            b50, b75 = hit_mask(baseline_group)
            c50, c75 = hit_mask(compare_group)
            areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])

            for i in range(len(gt_boxes)):
                cname = DEFAULT_CLASSES[int(gt_cls[i])]
                per_class[cname]["gt"] += 1
                per_class[cname]["hit50"] += int(b50[i])
                per_class[cname]["hit75"] += int(b75[i])

                vcount = int(vis["visible_tiles"][i])
                fcount = int(vis["fully_visible_tiles"][i])
                scale_tag = "es_le144" if areas[i] <= 144 else ("small_le1024" if areas[i] <= 1024 else "med_large")
                vis_tag = "multi_tile" if vcount >= 2 else "single_tile"
                clip_tag = "always_clipped" if fcount == 0 else "has_full_tile"
                for key in (f"{vis_tag}_{clip_tag}", scale_tag, "all"):
                    strata[key]["gt"] += 1
                    strata[key]["hit50_base"] += int(b50[i])
                    strata[key]["hit75_base"] += int(b75[i])
                    strata[key]["hit50_cmp"] += int(c50[i])
                    strata[key]["hit75_cmp"] += int(c75[i])

    return {
        "images": len(pred_files),
        "baseline_group": baseline_group,
        "compare_group": compare_group,
        "strata": {
            k: {
                **v,
                "recall50_base": round(v["hit50_base"] / max(1, v["gt"]) * 100, 2),
                "recall75_base": round(v["hit75_base"] / max(1, v["gt"]) * 100, 2),
                "recall75_cmp": round(v["hit75_cmp"] / max(1, v["gt"]) * 100, 2),
            }
            for k, v in sorted(strata.items())
        },
        "per_class_recall": {
            k: {
                **v,
                "recall50": round(v["hit50"] / max(1, v["gt"]) * 100, 2),
                "recall75": round(v["hit75"] / max(1, v["gt"]) * 100, 2),
            }
            for k, v in per_class.items()
        },
    }


def export_coco_predictions(run_dir: Path, groups: tuple[str, ...] = ("A", "V", "S")) -> list[Path]:
    """Aggregate per-image prediction JSONs into flat COCO detection lists for official evaluation."""
    pred_files = sorted((run_dir / "predictions").glob("*.json"))
    if not pred_files:
        raise FileNotFoundError(f"No prediction JSON files in {run_dir / 'predictions'}")
    buckets: dict[str, list[dict]] = {g: [] for g in groups}
    for pfile in pred_files:
        rec = json.loads(pfile.read_text(encoding="utf-8"))
        for g in groups:
            rows = rec.get(g) if g in rec else rec.get("groups", {}).get(g, [])
            if rows:
                buckets[g].extend(rows)
    written: list[Path] = []
    for g, dets in buckets.items():
        if dets:
            out_path = run_dir / f"coco_predictions_{g}.json"
            out_path.write_text(json.dumps(dets), encoding="utf-8")
            written.append(out_path)
    return written


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, default=Path("labels.zip"))
    p.add_argument("--images", type=Path, default=None)
    p.add_argument("--run", type=Path, default=None)
    p.add_argument("--split", default="val")
    p.add_argument("--base", default="A")
    p.add_argument("--cmp", default="V")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--export-coco", action="store_true")
    args = p.parse_args()

    if args.run and args.export_coco:
        export_coco_predictions(args.run)

    if args.run and args.images:
        report = diagnose_run_predictions(args.run, args.labels, args.images, args.split, args.base, args.cmp)
    else:
        report = analyze_label_distribution(args.labels, args.split)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
