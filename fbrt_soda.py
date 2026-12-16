"""Aligned FBRT-YOLO (AAAI 2025, galaxy-oss/FCM) training & cross-tile A/M/V/S evaluation on SODA-D.

Keeps FBRT-YOLO's forked YOLOv8 runtime isolated under --fbrt-repo (default: third_party/FBRT-YOLO)
while sharing the exact SODA-D tiling, RFS, sliver filtering, cross-tile geometry (A/M/V/S),
per-class 100-box NMS, and COCO export protocol with YOLO11s and BUTR-S.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from yolo11_soda import (
    GROUPS,
    TILE,
    compute_metrics,
    evaluate_predictions_from_tiles,
    normalize_eval_device,
    prepare,
)


def attach_fbrt_runtime(repo_dir: Path) -> None:
    repo = repo_dir.resolve()
    if not (repo / "ultralytics").is_dir():
        raise FileNotFoundError(
            f"FBRT-YOLO repo not found at {repo}. Clone https://github.com/galaxy-oss/FCM.git first "
            "or run via run_server_b_fbrt.sh."
        )
    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if repo_str not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([repo_str, *parts])
    # Prevent PyTorch 2.6+ weights_only=True default from breaking YOLOv8 8.0.x checkpoint loads.
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def train_fbrt(args: argparse.Namespace) -> None:
    attach_fbrt_runtime(Path(args.fbrt_repo))
    from ultralytics import YOLO

    model = YOLO(args.model)
    train_kwargs = dict(
        data=str(Path(args.cache) / "tiles" / "soda_d.yaml"),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        project=args.project,
        name=args.name,
        exist_ok=True,
        cache=False,
        optimizer=args.optimizer,
        patience=args.epochs,
        mosaic=1.0,
        close_mosaic=args.close_mosaic,
    )
    if args.weights_init:
        model = model.load(args.weights_init)
    model.train(**train_kwargs)


def evaluate_fbrt(args: argparse.Namespace) -> None:
    attach_fbrt_runtime(Path(args.fbrt_repo))
    from ultralytics import YOLO

    cache = Path(args.cache)
    meta = json.loads((cache / "tiles" / "val_meta.json").read_text(encoding="utf-8"))
    model = YOLO(args.weights)
    eval_device = normalize_eval_device(args.device)
    out = Path(args.output)
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    records = []
    items = list(meta.items())
    if args.max_val:
        items = items[: args.max_val]

    for idx, (n, info) in enumerate(items, 1):
        tile_files = [str(cache / "tiles" / "images" / "val" / f"{stem}.jpg") for stem, _, _ in info["tiles"]]
        coords = [(int(x), int(y)) for _, x, y in info["tiles"]]
        results = model.predict(
            tile_files,
            imgsz=args.imgsz,
            device=eval_device,
            conf=args.conf,
            iou=0.7,
            max_det=300,
            batch=args.eval_batch,
            verbose=False,
        )
        tile_groups = []
        for r, (x, y) in zip(results, coords):
            if len(r.boxes):
                b = r.boxes.xyxy.cpu() + torch.tensor([x, y, x, y], dtype=torch.float32)
                b[:, 0::2].clamp_(0, info["width"])
                b[:, 1::2].clamp_(0, info["height"])
                s = r.boxes.conf.cpu().unsqueeze(1)
                k = r.boxes.cls.cpu().unsqueeze(1)
                tile_groups.append(torch.cat((b, s, k), dim=1).float())
            else:
                tile_groups.append(torch.empty((0, 6), dtype=torch.float32))
        grouped = evaluate_predictions_from_tiles(
            tile_groups,
            coords,
            info["width"],
            info["height"],
            min_score=args.pair_min_score,
            min_pair_iou=args.pair_min_iou,
        )
        for g in GROUPS:
            for item in grouped[g]:
                item["image_id"] = int(n)
        rec = {"image": n, "groups": grouped}
        records.append(rec)
        (pred_dir / f"{n}.json").write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
        if idx % 200 == 0 or idx == len(items):
            print(f"evaluated {idx}/{len(items)} images", flush=True)

    result = compute_metrics(args, records)
    result["detector"] = f"FBRT-YOLO ({Path(args.model).stem})"
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.export_coco:
        for g in GROUPS:
            det = [x for r in records for x in r["groups"][g]]
            (out / f"coco_predictions_{g}.json").write_text(json.dumps(det), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("prepare", "train", "eval", "all"), default="all")
    p.add_argument("--fbrt-repo", default="third_party/FBRT-YOLO")
    p.add_argument("--images", default="Images.zip")
    p.add_argument("--labels", default="labels.zip")
    p.add_argument("--cache", default="cache-fbrt-base")
    p.add_argument("--reuse-images-from", default="")
    p.add_argument("--model", default="configs/models/fbrt_yolov8s_soda.yaml")
    p.add_argument("--weights-init", default="", help="Optional pretrained FBRT checkpoint (.pt)")
    p.add_argument("--weights", default="runs/fbrt_f0_800/seed41/weights/best.pt")
    p.add_argument("--output", default="runs/eval_fbrt_f0_800/seed41")
    p.add_argument("--project", default="runs/fbrt_f0_800")
    p.add_argument("--name", default="seed41")
    p.add_argument("--device", default="0,1")
    p.add_argument("--imgsz", type=int, default=TILE)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--optimizer", default="SGD")
    p.add_argument("--close-mosaic", type=int, default=15)
    p.add_argument("--max-train", type=int, default=0)
    p.add_argument("--max-val", type=int, default=0)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--pair-min-score", type=float, default=0.02)
    p.add_argument("--pair-min-iou", type=float, default=0.35)
    p.add_argument("--min-retained-ratio", type=float, default=0.0)
    p.add_argument("--min-box-px", type=float, default=0.0)
    p.add_argument("--rfs-json", default="")
    p.add_argument("--export-coco", action="store_true")
    args = p.parse_args()
    if args.stage in ("prepare", "all"):
        prepare(args)
    if args.stage in ("train", "all"):
        train_fbrt(args)
    if args.stage in ("eval", "all"):
        evaluate_fbrt(args)


if __name__ == "__main__":
    main()
