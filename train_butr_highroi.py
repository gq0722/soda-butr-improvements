"""Aligned BUTR-S High-ROI fine-tuning & cross-tile A/M/V/S evaluation on SODA-D.

Mirrors the YOLO11s ablation recipe for clean cross-architecture comparison:
  1. Tile upsampling to 1152x1152 (divisible by 32; matches Faster R-CNN/CFINet 1200 scale)
  2. Scale-normalized box/GIoU loss (DomeCriterion scale_norm_bbox=True) + expanded query budget (800)
  3. LVIS Repeat Factor Sampling (configs/rfs_train_t025.json) + clipped-sliver filtering (>=25%, >=2px)
  4. Shared cross-tile geometry evaluation (A/M/V/S) + COCO prediction export
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from cross_tile_geometry import (
    DEFAULT_CLASSES,
    apply_group_and_nms,
    geometry_controls,
    prepare_pairs,
)

TILE = 800
STRIDE = 650
GROUPS = ("A", "M", "V", "S")


def origins(length: int) -> list[int]:
    end = max(0, length - TILE)
    return sorted({*range(0, end, STRIDE), end})


class ZipSodaDataset:
    def __init__(self, images_zip: Path, labels_zip: Path, split: str, limit: int = 0):
        self.images_zip = str(images_zip)
        self.labels_zip = str(labels_zip)
        self.split = split
        with zipfile.ZipFile(self.labels_zip) as lz:
            names = sorted(
                Path(k).stem
                for k in lz.namelist()
                if k.startswith(f"labels/{split}/") and k.endswith(".txt")
            )
        self.names = names[:limit] if limit else names
        self._iz: zipfile.ZipFile | None = None
        self._lz: zipfile.ZipFile | None = None

    def _ensure_open(self) -> None:
        if self._iz is None:
            self._iz = zipfile.ZipFile(self.images_zip)
            self._lz = zipfile.ZipFile(self.labels_zip)

    def read(self, name: str) -> tuple[Image.Image, list[tuple[int, float, float, float, float]]]:
        self._ensure_open()
        assert self._iz is not None and self._lz is not None
        im = Image.open(io.BytesIO(self._iz.read(f"{name}.jpg"))).convert("RGB")
        w, h = im.size
        raw = self._lz.read(f"labels/{self.split}/{name}.txt").decode().strip()
        rows: list[tuple[int, float, float, float, float]] = []
        if raw:
            for line in raw.splitlines():
                c, x, y, bw, bh = map(float, line.split())
                if bw > 0 and bh > 0:
                    rows.append(
                        (
                            int(c),
                            max(0.0, (x - bw / 2) * w),
                            max(0.0, (y - bh / 2) * h),
                            min(float(w), (x + bw / 2) * w),
                            min(float(h), (y + bh / 2) * h),
                        )
                    )
        return im, rows


def sample_epoch_names(names: list[str], rfs_json: Path | None, seed: int) -> list[str]:
    rng = random.Random(seed)
    if not rfs_json:
        out = names.copy()
        rng.shuffle(out)
        return out
    factors = json.loads(rfs_json.read_text(encoding="utf-8"))["image_factors"]
    expanded: list[str] = []
    for n in names:
        w = float(factors.get(n, {}).get("weight", 1.0))
        base = int(w)
        rep = base + (1 if rng.random() < (w - base) else 0)
        expanded.extend([n] * max(1, rep))
    rng.shuffle(expanded)
    return expanded


def extract_train_tiles(
    im: Image.Image,
    rows: list[tuple[int, float, float, float, float]],
    min_retained_ratio: float,
    min_box_px: float,
    empty_tile_prob: float,
    rng: random.Random,
) -> list[tuple[torch.Tensor, dict[str, torch.Tensor]]]:
    items = []
    for y in origins(im.height):
        for x in origins(im.width):
            boxes = []
            labels = []
            for cls_id, l0, t0, r0, d0 in rows:
                orig_area = max(0.0, r0 - l0) * max(0.0, d0 - t0)
                l, t = max(float(x), l0), max(float(y), t0)
                r, d = min(float(x + TILE), r0), min(float(y + TILE), d0)
                w, h = r - l, d - t
                if w <= 0 or h <= 0:
                    continue
                if min_box_px > 0 and min(w, h) < min_box_px:
                    continue
                if min_retained_ratio > 0 and orig_area > 0 and (w * h) / orig_area < min_retained_ratio:
                    continue
                boxes.append([((l + r) / 2 - x) / TILE, ((t + d) / 2 - y) / TILE, w / TILE, h / TILE])
                labels.append(cls_id)
            if not boxes and rng.random() >= empty_tile_prob:
                continue
            tile = pil_to_tensor(im.crop((x, y, x + TILE, y + TILE)))
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor(labels, dtype=torch.long),
            }
            items.append((tile, target))
    return items


def build_model_and_components(args: argparse.Namespace):
    from src.core import YAMLConfig

    cfg = YAMLConfig(
        args.config,
        num_classes=len(DEFAULT_CLASSES),
        eval_spatial_size=[args.imgsz, args.imgsz],
        HGNetv2={"pretrained": False},
    )
    model = cfg.model.cuda()
    criterion = cfg.criterion.cuda()
    post = cfg.postprocessor.cuda()
    return cfg, model, criterion, post


def make_optimizer(model: torch.nn.Module, lr: float, backbone_lr: float, weight_decay: float):
    backbone_decay, backbone_nodecay, head_decay, head_nodecay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_backbone = "backbone" in name
        no_decay = any(k in name for k in ("norm", "bn", "bias"))
        if is_backbone and not no_decay:
            backbone_decay.append(param)
        elif is_backbone and no_decay:
            backbone_nodecay.append(param)
        elif no_decay:
            head_nodecay.append(param)
        else:
            head_decay.append(param)
    groups = [
        {"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay},
        {"params": backbone_nodecay, "lr": backbone_lr, "weight_decay": 0.0},
        {"params": head_decay, "lr": lr, "weight_decay": weight_decay},
        {"params": head_nodecay, "lr": lr, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.999))


def resize_batch(images: torch.Tensor, imgsz: int) -> torch.Tensor:
    if images.shape[-1] == imgsz and images.shape[-2] == imgsz:
        return images
    return F.interpolate(images, size=(imgsz, imgsz), mode="bilinear", align_corners=False)


def low_memory(min_free_gb: float = 1.5) -> bool:
    free, _ = torch.cuda.mem_get_info()
    return free < min_free_gb * (1024**3)


def save_ckpt(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.inference_mode()
def evaluate_cross_tile(
    args: argparse.Namespace,
    val_ds: ZipSodaDataset,
    model: torch.nn.Module,
    post: torch.nn.Module,
    out_dir: Path,
) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    model.eval()
    post.eval()
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else (torch.float16 if args.amp == "fp16" else None)

    gtdata = {
        "info": {},
        "images": [],
        "annotations": [],
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(DEFAULT_CLASSES)],
    }
    records = []
    t0 = time.monotonic()

    for idx, name in enumerate(val_ds.names, 1):
        im, rows = val_ds.read(name)
        w, h = im.size
        gtdata["images"].append({"id": int(name), "width": w, "height": h})
        for cls_id, l, t, r, d in rows:
            gtdata["annotations"].append(
                {
                    "id": len(gtdata["annotations"]) + 1,
                    "image_id": int(name),
                    "category_id": cls_id + 1,
                    "bbox": [l, t, r - l, d - t],
                    "area": (r - l) * (d - t),
                    "iscrowd": 0,
                }
            )

        coords = [(x, y) for y in origins(h) for x in origins(w)]
        tiles_t = [pil_to_tensor(im.crop((x, y, x + TILE, y + TILE))) for x, y in coords]
        tile_groups = []
        for s in range(0, len(tiles_t), args.eval_batch):
            chunk = torch.stack(tiles_t[s : s + args.eval_batch]).cuda(non_blocking=True).float().div_(255.0)
            chunk = resize_batch(chunk, args.imgsz)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                outputs = model(chunk)
            sizes = torch.tensor([[TILE, TILE]] * len(chunk), device="cuda")
            preds = post(outputs, sizes)
            for p, (x, y) in zip(preds, coords[s : s + args.eval_batch]):
                b = p["boxes"].float().clamp(0, TILE).cpu() + torch.tensor([x, y, x, y], dtype=torch.float32)
                b[:, 0::2].clamp_(0, w)
                b[:, 1::2].clamp_(0, h)
                det = torch.cat((b, p["scores"].float()[:, None].cpu(), p["labels"].float()[:, None].cpu()), dim=1)
                tile_groups.append(det)

        all_rows = torch.cat(tile_groups, dim=0) if tile_groups else torch.empty((0, 6), dtype=torch.float32)
        pairs = prepare_pairs(tile_groups, coords, tile_size=TILE, min_score=0.02, min_pair_iou=0.35)
        boxes = geometry_controls(all_rows, pairs, w, h, sweep=False, tile_size=TILE) if len(pairs) else {}

        grouped = {}
        for g in GROUPS:
            items = apply_group_and_nms(all_rows, pairs, g, boxes, w, h, num_classes=len(DEFAULT_CLASSES))
            for item in items:
                item["image_id"] = int(name)
            grouped[g] = items

        rec = {"image": name, "groups": grouped}
        records.append(rec)
        (pred_dir / f"{name}.json").write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
        if idx % 200 == 0 or idx == len(val_ds.names):
            print(
                f"val {idx}/{len(val_ds.names)} elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    coco = COCO()
    coco.dataset = gtdata
    coco.createIndex()
    scores = {}
    for g in GROUPS:
        det = [x for r in records for x in r["groups"][g]]
        pred = coco.loadRes(det) if det else COCO()
        if not det:
            pred.dataset = dict(gtdata, annotations=[])
            pred.createIndex()
        ev = COCOeval(coco, pred, "bbox")
        ev.params.areaRng.append([0, 144])
        ev.params.areaRngLbl.append("extremely_small")
        ev.evaluate()
        ev.accumulate()
        q = ev.eval["precision"]
        mean = lambda x: float(x[x >= 0].mean() * 100) if np.any(x >= 0) else None
        scores[g] = {
            "AP": mean(q[:, :, :, 0, -1]),
            "AP50": mean(q[0, :, :, 0, -1]),
            "AP75": mean(q[5, :, :, 0, -1]),
            "APeS": mean(q[:, :, :, 4, -1]),
            "class_AP": [mean(q[:, :, i, 0, -1]) for i in range(len(DEFAULT_CLASSES))],
        }
        if args.export_coco and g in ("A", "V", "S"):
            (out_dir / f"coco_predictions_{g}.json").write_text(json.dumps(det), encoding="utf-8")

    summary = {
        "detector": "BUTR-S-HighROI",
        "config": str(args.config),
        "imgsz": int(args.imgsz),
        "epochs": int(args.epochs),
        "rfs_json": str(args.rfs_json),
        "min_retained_ratio": float(args.min_retained_ratio),
        "min_box_px": float(args.min_box_px),
        "empty_tile_prob": float(args.empty_tile_prob),
        "val_images": len(val_ds.names),
        "groups": scores,
        "protocol": "converted SODA-D labels; shared cross-tile protocol with YOLO11s; official ignore regions not included",
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/models/BUTR-S-SODA-HighROI.yml")
    p.add_argument("--init-checkpoint", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--labels", default="labels.zip")
    p.add_argument("--rfs-json", default="configs/rfs_train_t025.json")
    p.add_argument("--out", required=True)
    p.add_argument("--imgsz", type=int, default=1152)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=6.5e-5)
    p.add_argument("--min-retained-ratio", type=float, default=0.25)
    p.add_argument("--min-box-px", type=float, default=2.0)
    p.add_argument("--empty-tile-prob", type=float, default=0.10)
    p.add_argument("--amp", choices=("bf16", "fp16", "off"), default="bf16")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--max-train", type=int, default=0)
    p.add_argument("--max-val", type=int, default=0)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--export-coco", action="store_true")
    args = p.parse_args()

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "last.pth"

    _, model, criterion, post = build_model_and_components(args)
    optimizer = make_optimizer(model, args.lr, args.backbone_lr, args.weight_decay)

    start_epoch = 0
    offset = 0
    step = 0
    if ckpt_path.exists() and not args.eval_only:
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch = saved["epoch"]
        offset = saved["offset"]
        step = saved["step"]
        print(f"Resumed from {ckpt_path}: epoch={start_epoch} offset={offset} step={step}", flush=True)
    else:
        src = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        state = src["model"] if "model" in src else src
        own = model.state_dict()
        compatible = {}
        skipped = []
        for k, v in state.items():
            if k in own and own[k].shape == v.shape:
                compatible[k] = v
            else:
                skipped.append(k)
        # Only resolution-dependent spatial buffers (anchors / valid_mask) may differ across imgsz.
        unexpected_skips = [k for k in skipped if not (k.endswith(".anchors") or k.endswith(".valid_mask"))]
        if unexpected_skips:
            raise RuntimeError(f"Unexpected checkpoint mismatches: {unexpected_skips[:10]}")
        model.load_state_dict(compatible, strict=False)
        print(
            f"Loaded init checkpoint {args.init_checkpoint} (step={src.get('step')}, "
            f"loaded={len(compatible)}, skipped_buffers={skipped})",
            flush=True,
        )

    val_ds = ZipSodaDataset(Path(args.images), Path(args.labels), "val", limit=args.max_val)
    if args.eval_only:
        evaluate_cross_tile(args, val_ds, model, post, out_dir)
        return

    train_ds = ZipSodaDataset(Path(args.images), Path(args.labels), "train", limit=args.max_train)
    rfs_path = Path(args.rfs_json) if args.rfs_json else None
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else (torch.float16 if args.amp == "fp16" else None)

    def prepare_group(names_list: list[str], ix: int, epoch: int):
        rng = random.Random(args.seed + epoch * 100000 + ix)
        batch = []
        for n in names_list[ix : ix + 4]:
            im, rows = train_ds.read(n)
            batch.extend(
                extract_train_tiles(
                    im, rows, args.min_retained_ratio, args.min_box_px, args.empty_tile_prob, rng
                )
            )
        rng.shuffle(batch)
        chunks = []
        for k in range(0, len(batch), args.batch_size):
            sub = batch[k : k + args.batch_size]
            if not sub:
                continue
            imgs = torch.stack([im_t for im_t, _ in sub]).pin_memory()
            tgts = [{key: val.pin_memory() for key, val in tgt.items()} for _, tgt in sub]
            chunks.append((imgs, tgts))
        return chunks

    clock = time.monotonic()
    total_tiles = 0
    for epoch in range(start_epoch, args.epochs):
        model.train()
        # Cosine-like two-step decay on final two epochs
        lr_scale = 0.25 if epoch >= args.epochs - 1 else (0.5 if epoch >= args.epochs - 2 else 1.0)
        for idx_g, g in enumerate(optimizer.param_groups):
            base_lr = args.backbone_lr if idx_g < 2 else args.lr
            g["lr"] = base_lr * lr_scale

        names_list = sample_epoch_names(train_ds.names, rfs_path, seed=args.seed + epoch)
        print(
            f"=== Epoch {epoch+1}/{args.epochs} | images={len(names_list)} | offset={offset} | lr_scale={lr_scale} ===",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = None
            for ix in range(offset, len(names_list), 4):
                if pending is None:
                    pending = worker.submit(prepare_group, names_list, ix, epoch)
                chunks = pending.result()
                if ix + 4 < len(names_list):
                    pending = worker.submit(prepare_group, names_list, ix + 4, epoch)
                if low_memory():
                    save_ckpt(
                        ckpt_path,
                        {"epoch": epoch, "offset": ix, "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()},
                    )
                    raise SystemExit(75)
                for host_images, host_targets in chunks:
                    count = len(host_targets)
                    gpu_images = host_images.cuda(non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    loss_val = 0.0
                    for j in range(0, count, args.micro_batch):
                        imgs = resize_batch(gpu_images[j : j + args.micro_batch].float().div_(255.0), args.imgsz)
                        tgts = [
                            {key: val.cuda(non_blocking=True) for key, val in tgt.items()}
                            for tgt in host_targets[j : j + args.micro_batch]
                        ]
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                            out = model(imgs, tgts, epoch)
                            loss_dict = criterion(
                                out, tgts, epoch=epoch, step=step, global_step=step, epoch_step=len(names_list)
                            )
                            part = sum(loss_dict.values()) * (len(tgts) / count)
                        part.backward()
                        loss_val += float(part.detach())
                        del out, loss_dict, part
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                    if not (torch.isfinite(norm) and math.isfinite(loss_val)):
                        optimizer.zero_grad(set_to_none=True)
                        print(f"skipped non-finite update epoch={epoch+1} ix={ix} step={step}", flush=True)
                        continue
                    optimizer.step()
                    step += 1
                    total_tiles += count
                    if step % 100 == 0 or total_tiles <= 24:
                        dt = max(1e-6, time.monotonic() - clock)
                        mem_mb = torch.cuda.max_memory_reserved() // (1024 * 1024)
                        print(
                            f"epoch={epoch+1} ix={ix}/{len(names_list)} step={step} "
                            f"loss={loss_val:.4f} tiles/s={total_tiles/dt:.2f} peak_MiB={mem_mb}",
                            flush=True,
                        )
                if ix == 0 or ix % 128 == 0:
                    save_ckpt(
                        ckpt_path,
                        {
                            "epoch": epoch,
                            "offset": min(ix + 4, len(names_list)),
                            "step": step,
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                        },
                    )
        offset = 0
        save_ckpt(
            ckpt_path,
            {"epoch": epoch + 1, "offset": 0, "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()},
        )
        print(f"Completed epoch {epoch+1}/{args.epochs}", flush=True)

    evaluate_cross_tile(args, val_ds, model, post, out_dir)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
