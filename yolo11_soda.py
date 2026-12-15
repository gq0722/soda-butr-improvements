"""Aligned YOLO11s tiling, training, and cross-tile evaluation on SODA-D."""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cross_tile_geometry import (
    DEFAULT_CLASSES,
    apply_group_and_nms,
    geometry_controls,
    prepare_pairs,
)

CLASSES = DEFAULT_CLASSES
TILE = 800
STRIDE = 650
GROUPS = ("A", "M", "V", "S")


def origins(n: int) -> list[int]:
    end = max(0, n - TILE)
    return sorted(set(range(0, end, STRIDE)) | {end})


def read_labels(z: zipfile.ZipFile, split: str, name: str) -> np.ndarray:
    raw = z.read(f"labels/{split}/{name}.txt").decode().strip()
    if not raw:
        return np.empty((0, 5), dtype=np.float32)
    return np.fromstring(raw, sep=" ").reshape(-1, 5)


def xyxy_from_yolo(rows: np.ndarray, width: int, height: int) -> np.ndarray:
    if not len(rows):
        return np.empty((0, 5), dtype=np.float32)
    c, x, y, bw, bh = rows.T
    return np.stack(
        ((x - bw / 2) * width, (y - bh / 2) * height, (x + bw / 2) * width, (y + bh / 2) * height, c),
        axis=1,
    ).astype(np.float32)


def extract(
    images_zip: str | Path,
    labels_zip: str | Path,
    cache: Path,
    split: str,
    limit: int,
) -> list[str]:
    di, dl = cache / "images" / split, cache / "labels" / split
    di.mkdir(parents=True, exist_ok=True)
    dl.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(images_zip) as iz, zipfile.ZipFile(labels_zip) as lz:
        names = sorted(
            Path(k).stem for k in lz.namelist() if k.startswith(f"labels/{split}/") and k.endswith(".txt")
        )
        names = names[:limit] if limit else names
        for n in names:
            img_path = di / f"{n}.jpg"
            lbl_path = dl / f"{n}.txt"
            if not img_path.exists():
                img_path.write_bytes(iz.read(f"{n}.jpg"))
            if not lbl_path.exists():
                lbl_path.write_bytes(lz.read(f"labels/{split}/{n}.txt"))
    return names


def clip_boxes_for_tile(
    boxes_xyxy: np.ndarray,
    x: int,
    y: int,
    tile_size: int = TILE,
    min_retained_ratio: float = 0.0,
    min_box_px: float = 0.0,
) -> list[str]:
    """Clip full-image xyxy+cls boxes to a tile, optionally dropping tiny clipped slivers."""
    lines = []
    for l0, t0, r0, d0, c in boxes_xyxy:
        orig_area = max(0.0, r0 - l0) * max(0.0, d0 - t0)
        l, t = max(l0, x), max(t0, y)
        r, d = min(r0, x + tile_size), min(d0, y + tile_size)
        w, h = r - l, d - t
        if w <= 0 or h <= 0:
            continue
        if min_box_px > 0 and min(w, h) < min_box_px:
            continue
        if min_retained_ratio > 0 and orig_area > 0 and (w * h) / orig_area < min_retained_ratio:
            continue
        lines.append(
            f"{int(c)} {((l + r) / 2 - x) / tile_size:.8f} {((t + d) / 2 - y) / tile_size:.8f} "
            f"{w / tile_size:.8f} {h / tile_size:.8f}"
        )
    return lines


def tile_split(
    cache: Path,
    names: list[str],
    split: str,
    min_retained_ratio: float = 0.0,
    min_box_px: float = 0.0,
) -> dict[str, list[str]]:
    out = cache / "tiles"
    di, dl = out / "images" / split, out / "labels" / split
    di.mkdir(parents=True, exist_ok=True)
    dl.mkdir(parents=True, exist_ok=True)
    meta = {}
    tile_paths: dict[str, list[str]] = {}
    for n in names:
        with Image.open(cache / "images" / split / f"{n}.jpg") as im:
            im = im.convert("RGB")
            raw_lbl = (cache / "labels" / split / f"{n}.txt").read_text(encoding="utf-8").strip()
            arr = np.fromstring(raw_lbl, sep=" ").reshape(-1, 5) if raw_lbl else np.empty((0, 5), dtype=np.float32)
            boxes = xyxy_from_yolo(arr, im.width, im.height)
            tiles = []
            paths_for_img = []
            for y in origins(im.height):
                for x in origins(im.width):
                    stem = f"{n}_{x}_{y}"
                    ip, lp = di / f"{stem}.jpg", dl / f"{stem}.txt"
                    if not ip.exists():
                        im.crop((x, y, x + TILE, y + TILE)).save(ip, quality=95)
                    if not lp.exists() or split == "train":
                        lines = clip_boxes_for_tile(
                            boxes,
                            x,
                            y,
                            tile_size=TILE,
                            min_retained_ratio=min_retained_ratio if split == "train" else 0.0,
                            min_box_px=min_box_px if split == "train" else 0.0,
                        )
                        lp.write_text("\n".join(lines), encoding="utf-8")
                    tiles.append([stem, x, y])
                    paths_for_img.append(f"./images/{split}/{stem}.jpg")
            meta[n] = {"width": im.width, "height": im.height, "tiles": tiles}
            tile_paths[n] = paths_for_img
    (out / f"{split}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return tile_paths


def build_train_list(
    tile_paths: dict[str, list[str]], rfs_json: Path | None, seed: int = 41
) -> list[str]:
    """Build tile path list for Ultralytics train.txt, applying RFS repeats without duplicating JPEGs."""
    if not rfs_json:
        return [p for paths in tile_paths.values() for p in paths]
    data = json.loads(rfs_json.read_text(encoding="utf-8"))["image_factors"]
    rng = np.random.default_rng(seed)
    lines: list[str] = []
    for name, paths in tile_paths.items():
        w = float(data.get(name, {}).get("weight", 1.0))
        base = int(w)
        rep = base + (1 if rng.random() < (w - base) else 0)
        for _ in range(max(1, rep)):
            lines.extend(paths)
    return lines


def prepare(args: argparse.Namespace) -> None:
    cache = Path(args.cache)
    tr = extract(args.images, args.labels, cache, "train", args.max_train)
    va = extract(args.images, args.labels, cache, "val", args.max_val)
    tr_paths = tile_split(
        cache, tr, "train", min_retained_ratio=args.min_retained_ratio, min_box_px=args.min_box_px
    )
    tile_split(cache, va, "val", min_retained_ratio=0.0, min_box_px=0.0)
    rfs_path = Path(args.rfs_json) if args.rfs_json else None
    train_lines = build_train_list(tr_paths, rfs_path, seed=args.seed)
    train_list_file = cache / "tiles" / "train.txt"
    train_list_file.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    yaml_path = cache / "tiles" / "soda_d.yaml"
    yaml_path.write_text(
        f"path: {yaml_path.parent.resolve().as_posix()}\ntrain: train.txt\nval: images/val\n"
        f"nc: {len(CLASSES)}\nnames: {json.dumps(CLASSES)}\n",
        encoding="utf-8",
    )


def evaluate_predictions_from_tiles(
    tile_groups: list[torch.Tensor],
    coords: list[tuple[int, int]],
    width: int,
    height: int,
    min_score: float = 0.02,
    min_pair_iou: float = 0.35,
    nms_iou: float = 0.5,
    max_per_class: int = 100,
) -> dict[str, list[dict]]:
    """Run aligned cross-tile pairing, geometry rules A/M/V/S, and per-class NMS."""
    rows = torch.cat(tile_groups, dim=0) if tile_groups else torch.empty((0, 6), dtype=torch.float32)
    pairs = prepare_pairs(
        tile_groups, coords, tile_size=TILE, min_score=min_score, min_pair_iou=min_pair_iou
    )
    boxes = geometry_controls(rows, pairs, width, height, sweep=False, tile_size=TILE) if len(pairs) else {}
    return {
        group: apply_group_and_nms(
            rows,
            pairs,
            group,
            boxes,
            width,
            height,
            num_classes=len(CLASSES),
            nms_iou=nms_iou,
            max_per_class=max_per_class,
        )
        for group in GROUPS
    }


def evaluate(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    cache = Path(args.cache)
    meta = json.loads((cache / "tiles" / "val_meta.json").read_text(encoding="utf-8"))
    model = YOLO(args.weights)
    out = Path(args.output)
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for n, info in meta.items():
        tile_groups = []
        coords = []
        for stem, x, y in info["tiles"]:
            r = model.predict(
                str(cache / "tiles" / "images" / "val" / f"{stem}.jpg"),
                imgsz=args.imgsz,
                device=args.device,
                conf=args.conf,
                iou=0.7,
                max_det=300,
                verbose=False,
            )[0]
            if len(r.boxes):
                b = r.boxes.xyxy.cpu() + torch.tensor([x, y, x, y], dtype=torch.float32)
                b[:, 0::2].clamp_(0, info["width"])
                b[:, 1::2].clamp_(0, info["height"])
                s = r.boxes.conf.cpu().unsqueeze(1)
                k = r.boxes.cls.cpu().unsqueeze(1)
                tile_groups.append(torch.cat((b, s, k), dim=1).float())
            else:
                tile_groups.append(torch.empty((0, 6), dtype=torch.float32))
            coords.append((int(x), int(y)))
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

    result = compute_metrics(args, records)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.export_coco:
        for g in GROUPS:
            det = [x for r in records for x in r["groups"][g]]
            (out / f"coco_predictions_{g}.json").write_text(json.dumps(det), encoding="utf-8")
    print(json.dumps(result, indent=2))


def compute_metrics(args: argparse.Namespace, records: list[dict]) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    cache = Path(args.cache)
    meta = json.loads((cache / "tiles" / "val_meta.json").read_text(encoding="utf-8"))
    data = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)],
        "info": {},
    }
    aid = 1
    with zipfile.ZipFile(args.labels) as z:
        for n, info in meta.items():
            data["images"].append({"id": int(n), "width": info["width"], "height": info["height"]})
            for l, t, r, d, k in xyxy_from_yolo(read_labels(z, "val", n), info["width"], info["height"]):
                data["annotations"].append(
                    {
                        "id": aid,
                        "image_id": int(n),
                        "category_id": int(k) + 1,
                        "bbox": [float(l), float(t), float(r - l), float(d - t)],
                        "area": float((r - l) * (d - t)),
                        "iscrowd": 0,
                    }
                )
                aid += 1
    coco = COCO()
    coco.dataset = data
    coco.createIndex()
    score = {}
    for g in GROUPS:
        det = [x for r in records for x in r["groups"][g]]
        if det:
            p = coco.loadRes(det)
        else:
            p = COCO()
            p.dataset = dict(data, annotations=[])
            p.createIndex()
        ev = COCOeval(coco, p, "bbox")
        ev.params.areaRng.append([0, 144])
        ev.params.areaRngLbl.append("extremely_small")
        ev.evaluate()
        ev.accumulate()
        q = ev.eval["precision"]
        mean = lambda x: float(x[x >= 0].mean() * 100) if np.any(x >= 0) else None
        score[g] = {
            "AP": mean(q[:, :, :, 0, -1]),
            "AP50": mean(q[0, :, :, 0, -1]),
            "AP75": mean(q[5, :, :, 0, -1]),
            "APeS": mean(q[:, :, :, 4, -1]),
            "class_AP": [mean(q[:, :, i, 0, -1]) for i in range(len(CLASSES))],
        }
    return {
        "detector": "YOLO11s",
        "weights": str(args.weights),
        "imgsz": int(args.imgsz),
        "tile": TILE,
        "stride": STRIDE,
        "groups": score,
        "protocol": "converted SODA-D labels; shared cross-tile protocol with BUTR-S; official ignore regions not included",
    }


def train(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    YOLO(args.model).train(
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
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("prepare", "train", "eval", "all"), default="all")
    p.add_argument("--images", default="Images.zip")
    p.add_argument("--labels", default="labels.zip")
    p.add_argument("--cache", default="yolo_soda_cache")
    p.add_argument("--weights", default="runs/yolo11s/seed41/weights/best.pt")
    p.add_argument("--model", default="yolo11s.pt")
    p.add_argument("--output", default="runs/yolo11s-geometry/seed41")
    p.add_argument("--project", default="runs/yolo11s")
    p.add_argument("--name", default="seed41")
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=TILE)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=41)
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
        train(args)
    if args.stage in ("eval", "all"):
        evaluate(args)


if __name__ == "__main__":
    main()
