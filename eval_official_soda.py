"""Exact official SODA-D evaluator aligned with shaunyuan22/SODA-mmdetection (SODADeval).

Matches official mmdet/datasets/sodad_eval/sodadeval.py:
  - catIds = [1..9] (excludes category_id=10 'ignore' during evaluation, matching sodad.py)
  - areaRng = [[0, 1024], [0, 144], [144, 400], [400, 1024], [1024, 2000]]
  - areaRngLbl = ['Small', 'eS', 'rS', 'gS', 'Normal']
  - Headline official AP / AP50 / AP75 use areaRng='Small' (0..1024 px^2) at maxDets=100.
  - Also reports standard COCO 'all' (0..1e10) and a diagnostic checking detections inside
    official category_id=10 ignore regions (ioa >= 0.5).
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

OFFICIAL_CAT_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
OFFICIAL_AREA_RANGES = [
    [0**2, 32**2],      # Small (official headline AP / AP50 / AP75)
    [0**2, 12**2],      # eS
    [12**2, 20**2],     # rS
    [20**2, 32**2],     # gS
    [32**2, 40 * 50],   # Normal (1024..2000)
    [0, 1e10],          # COCO_all (for direct comparison with converted protocol)
]
OFFICIAL_AREA_LABELS = ["Small", "eS", "rS", "gS", "Normal", "COCO_all"]


def run_official_eval(gt_dict: dict, dets: list[dict]) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    # Ensure every annotation has iscrowd=0 for pycocotools compatibility (official sodadeval sets iscrowd=0).
    gt_clean = copy.deepcopy(gt_dict)
    for ann in gt_clean["annotations"]:
        ann.setdefault("iscrowd", 0)

    coco_gt = COCO()
    coco_gt.dataset = gt_clean
    coco_gt.createIndex()
    if dets:
        coco_dt = coco_gt.loadRes(dets)
    else:
        coco_dt = COCO()
        coco_dt.dataset = dict(gt_clean, annotations=[])
        coco_dt.createIndex()

    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.catIds = OFFICIAL_CAT_IDS
    ev.params.areaRng = OFFICIAL_AREA_RANGES
    ev.params.areaRngLbl = OFFICIAL_AREA_LABELS
    ev.params.maxDets = [100, 300, 1000]
    ev.evaluate()
    ev.accumulate()
    p = ev.eval["precision"]  # [T, R, K, A, M]
    r = ev.eval["recall"]     # [T, K, A, M]
    mean = lambda x: float(x[x >= 0].mean() * 100) if np.any(x >= 0) else None
    cat_map = {c["id"]: c["name"] for c in gt_clean["categories"]}
    cat_names = [cat_map[cid] for cid in OFFICIAL_CAT_IDS]

    # Official SODADeval uses maxDets[0] (=100) for AP metrics!
    m100 = 0
    return {
        "official_AP_Small": mean(p[:, :, :, 0, m100]),
        "official_AP50_Small": mean(p[0, :, :, 0, m100]),
        "official_AP75_Small": mean(p[5, :, :, 0, m100]),
        "APeS": mean(p[:, :, :, 1, m100]),
        "APrS": mean(p[:, :, :, 2, m100]),
        "APgS": mean(p[:, :, :, 3, m100]),
        "APNormal": mean(p[:, :, :, 4, m100]),
        "COCO_AP_all": mean(p[:, :, :, 5, m100]),
        "COCO_AP50_all": mean(p[0, :, :, 5, m100]),
        "COCO_AP75_all": mean(p[5, :, :, 5, m100]),
        "AR100_Small": mean(r[:, :, 0, m100]),
        "class_AP_Small": {cat_names[i]: mean(p[:, :, i, 0, m100]) for i in range(len(cat_names))},
        "class_AP_COCO_all": {cat_names[i]: mean(p[:, :, i, 5, m100]) for i in range(len(cat_names))},
    }


def filter_dets_in_ignore(gt_dict: dict, dets: list[dict], ioa_thr: float = 0.5) -> tuple[list[dict], int]:
    """Diagnostic only: drop predictions whose intersection-over-det-area with cat=10 ignore boxes >= ioa_thr."""
    ign_by_img: dict[int, list[list[float]]] = {}
    for ann in gt_dict["annotations"]:
        if ann.get("ignore", 0) or ann.get("category_id") == 10:
            x, y, w, h = ann["bbox"]
            ign_by_img.setdefault(int(ann["image_id"]), []).append([x, y, x + w, y + h])
    ign_arr = {img_id: np.asarray(boxes, dtype=np.float32) for img_id, boxes in ign_by_img.items()}

    kept = []
    dropped = 0
    for d in dets:
        boxes = ign_arr.get(int(d["image_id"]))
        if boxes is None or len(boxes) == 0:
            kept.append(d)
            continue
        x, y, w, h = d["bbox"]
        area = max(w * h, 1e-6)
        ix1 = np.maximum(x, boxes[:, 0])
        iy1 = np.maximum(y, boxes[:, 1])
        ix2 = np.minimum(x + w, boxes[:, 2])
        iy2 = np.minimum(y + h, boxes[:, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        if float((inter / area).max()) >= ioa_thr:
            dropped += 1
        else:
            kept.append(d)
    return kept, dropped


def remap_predictions_by_filename(
    gt_dict: dict, dets: list[dict]
) -> tuple[list[dict], dict[str, int]]:
    """Align numeric stem image_ids (e.g. 14 from 00014.jpg) to official COCO image_id."""
    stem_to_official = {}
    for img in gt_dict["images"]:
        stem = Path(img["file_name"]).stem
        stem_to_official[stem] = int(img["id"])
        if stem.isdigit():
            stem_to_official[str(int(stem))] = int(img["id"])

    mapped = []
    skipped = 0
    for d in dets:
        raw_id = str(d["image_id"])
        official_id = stem_to_official.get(raw_id) or stem_to_official.get(raw_id.zfill(5))
        if official_id is None:
            skipped += 1
            continue
        item = dict(d)
        item["image_id"] = official_id
        mapped.append(item)
    return mapped, {"total_dets": len(dets), "mapped_dets": len(mapped), "skipped_dets": skipped}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gt-json", type=Path, required=True, help="Official SODA-D val.json / test.json")
    p.add_argument("--pred-json", type=Path, required=True, help="Flat COCO predictions JSON")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--check-ignore-filter", action="store_true")
    args = p.parse_args()

    gt = json.loads(args.gt_json.read_text(encoding="utf-8"))
    raw_dets = json.loads(args.pred_json.read_text(encoding="utf-8"))
    dets, map_stats = remap_predictions_by_filename(gt, raw_dets)

    official = run_official_eval(gt, dets)
    report: dict = {
        "gt_json": str(args.gt_json),
        "pred_json": str(args.pred_json),
        "mapping": map_stats,
        "official_SODADeval": official,
    }
    if args.check_ignore_filter:
        filtered, dropped = filter_dets_in_ignore(gt, dets, ioa_thr=0.5)
        report["diagnostic_drop_dets_in_cat10_ignore_ioa05"] = {
            "dropped_dets": dropped,
            "metrics": run_official_eval(gt, filtered),
        }

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
