"""Official SODA-D COCO evaluator supporting ignore regions and official scale buckets.

Evaluates any saved coco_predictions_*.json against an official SODA-D COCO JSON
(e.g. val.json / test.json with iscrowd/ignore regions) and reports both:
  1. Official SODA-D protocol (respecting ignore regions)
  2. Ignore-stripped ablation (to quantify the exact converted-vs-official gap)
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np


SODA_AREA_RANGES = [
    [0, 1e10],        # all
    [0, 144],         # eS (extremely small)
    [144, 400],       # rS (relatively small)
    [400, 1024],      # gS (generally small)
    [1024, 1e10],     # Normal
]
SODA_AREA_LABELS = ["all", "eS", "rS", "gS", "Normal"]


def run_eval(gt_dict: dict, dets: list[dict], max_dets: int = 100) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO()
    coco_gt.dataset = gt_dict
    coco_gt.createIndex()
    if dets:
        coco_dt = coco_gt.loadRes(dets)
    else:
        coco_dt = COCO()
        coco_dt.dataset = dict(gt_dict, annotations=[])
        coco_dt.createIndex()

    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.areaRng = SODA_AREA_RANGES
    ev.params.areaRngLbl = SODA_AREA_LABELS
    ev.params.maxDets = [1, 10, max_dets]
    ev.evaluate()
    ev.accumulate()
    p = ev.eval["precision"]
    mean = lambda x: float(x[x >= 0].mean() * 100) if np.any(x >= 0) else None
    cats = [c["name"] for c in sorted(gt_dict["categories"], key=lambda x: x["id"])]
    return {
        "AP": mean(p[:, :, :, 0, -1]),
        "AP50": mean(p[0, :, :, 0, -1]),
        "AP75": mean(p[5, :, :, 0, -1]),
        "APeS": mean(p[:, :, :, 1, -1]),
        "APrS": mean(p[:, :, :, 2, -1]),
        "APgS": mean(p[:, :, :, 3, -1]),
        "APNormal": mean(p[:, :, :, 4, -1]),
        "class_AP": {cats[i]: mean(p[:, :, i, 0, -1]) for i in range(len(cats))},
    }


def remap_predictions_by_filename(
    gt_dict: dict, dets: list[dict]
) -> tuple[list[dict], dict[str, int]]:
    """Align numeric stem image_ids (e.g. 123 from 00123.jpg) to official COCO image_id."""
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
    p.add_argument("--gt-json", type=Path, required=True, help="Official SODA-D COCO annotation JSON")
    p.add_argument("--pred-json", type=Path, required=True, help="Flat COCO predictions JSON")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--max-dets", type=int, default=100)
    args = p.parse_args()

    gt = json.loads(args.gt_json.read_text(encoding="utf-8"))
    raw_dets = json.loads(args.pred_json.read_text(encoding="utf-8"))
    dets, map_stats = remap_predictions_by_filename(gt, raw_dets)

    official = run_eval(gt, dets, max_dets=args.max_dets)
    gt_no_ignore = copy.deepcopy(gt)
    gt_no_ignore["annotations"] = [
        ann for ann in gt_no_ignore["annotations"] if not ann.get("ignore", 0) and not ann.get("iscrowd", 0)
    ]
    no_ignore = run_eval(gt_no_ignore, dets, max_dets=args.max_dets)

    report = {
        "gt_json": str(args.gt_json),
        "pred_json": str(args.pred_json),
        "mapping": map_stats,
        "official_with_ignore": official,
        "without_ignore": no_ignore,
        "ignore_delta_points": {
            k: round(official[k] - no_ignore[k], 4)
            for k in ("AP", "AP50", "AP75", "APeS", "APrS", "APgS", "APNormal")
            if official[k] is not None and no_ignore[k] is not None
        },
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
