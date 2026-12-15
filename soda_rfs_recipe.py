"""High-ROI SODA-D training helpers: Repeat Factor Sampling, sliver-safe tiling, and visible-edge loss."""
from __future__ import annotations

import argparse
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cross_tile_geometry import DEFAULT_CLASSES


def compute_repeat_factors(
    labels_zip: Path, split: str = "train", threshold: float = 0.25, max_repeat: float = 4.0
) -> dict:
    """Compute LVIS-style per-image Repeat Factor Sampling weights from YOLO labels."""
    img_classes: dict[str, list[int]] = {}
    class_img_counts: Counter[int] = Counter()

    with zipfile.ZipFile(labels_zip) as z:
        names = sorted(
            k for k in z.namelist() if k.startswith(f"labels/{split}/") and k.endswith(".txt")
        )
        for k in names:
            stem = Path(k).stem
            raw = z.read(k).decode().strip()
            if not raw:
                img_classes[stem] = []
                continue
            arr = np.fromstring(raw, sep=" ").reshape(-1, 5)
            cats = sorted({int(c) for c in arr[:, 0]})
            img_classes[stem] = cats
            for c in cats:
                class_img_counts[c] += 1

    num_images = len(img_classes)
    class_factors = {}
    for c in range(len(DEFAULT_CLASSES)):
        freq = class_img_counts[c] / max(1, num_images)
        factor = math.sqrt(threshold / max(freq, 1e-12)) if freq > 0 else 1.0
        class_factors[c] = min(max_repeat, max(1.0, factor))

    image_factors = {}
    effective_expected: Counter[int] = Counter()
    for stem, cats in img_classes.items():
        r_i = max((class_factors[c] for c in cats), default=1.0)
        image_factors[stem] = {"weight": round(r_i, 4)}
        for c in cats:
            effective_expected[c] += r_i

    return {
        "split": split,
        "images": num_images,
        "rfs_threshold": threshold,
        "max_repeat": max_repeat,
        "expected_epoch_images": round(sum(v["weight"] for v in image_factors.values()), 1),
        "class_factors": {
            DEFAULT_CLASSES[c]: {
                "raw_images": int(class_img_counts[c]),
                "factor": round(class_factors[c], 3),
                "expected_effective_images": round(float(effective_expected[c]), 1),
            }
            for c in range(len(DEFAULT_CLASSES))
        },
        "image_factors": image_factors,
    }


def clip_gt_with_visibility(
    gt_xyxy: torch.Tensor,
    tile_x: int,
    tile_y: int,
    tile_size: int,
    img_w: int,
    img_h: int,
    min_retained_ratio: float = 0.25,
    min_side_px: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clip full-image GT boxes to tile coordinates and return (local_xyxy, visible_edge_mask, keep_mask).

    visible_edge_mask is True for edges NOT cut by an internal tile boundary.
    External image borders remain marked visible.
    """
    if len(gt_xyxy) == 0:
        empty_b = torch.empty((0, 4), dtype=gt_xyxy.dtype, device=gt_xyxy.device)
        empty_m = torch.empty((0, 4), dtype=torch.bool, device=gt_xyxy.device)
        empty_k = torch.empty((0,), dtype=torch.bool, device=gt_xyxy.device)
        return empty_b, empty_m, empty_k

    xe, ye = tile_x + tile_size, tile_y + tile_size
    orig_w = (gt_xyxy[:, 2] - gt_xyxy[:, 0]).clamp_min(0)
    orig_h = (gt_xyxy[:, 3] - gt_xyxy[:, 1]).clamp_min(0)
    orig_area = (orig_w * orig_h).clamp_min(1e-6)

    clipped = torch.stack(
        (
            gt_xyxy[:, 0].clamp(min=float(tile_x), max=float(xe)),
            gt_xyxy[:, 1].clamp(min=float(tile_y), max=float(ye)),
            gt_xyxy[:, 2].clamp(min=float(tile_x), max=float(xe)),
            gt_xyxy[:, 3].clamp(min=float(tile_y), max=float(ye)),
        ),
        dim=1,
    )
    cw = (clipped[:, 2] - clipped[:, 0]).clamp_min(0)
    ch = (clipped[:, 3] - clipped[:, 1]).clamp_min(0)
    retained = (cw * ch) / orig_area
    keep = (cw >= min_side_px) & (ch >= min_side_px) & (retained >= min_retained_ratio)

    # Edge visibility: an edge is truncated only if clipped at an *internal* tile border.
    vis_l = ~((gt_xyxy[:, 0] < tile_x) & (tile_x > 0))
    vis_t = ~((gt_xyxy[:, 1] < tile_y) & (tile_y > 0))
    vis_r = ~((gt_xyxy[:, 2] > xe) & (xe < img_w))
    vis_b = ~((gt_xyxy[:, 3] > ye) & (ye < img_h))
    vis_mask = torch.stack((vis_l, vis_t, vis_r, vis_b), dim=1)

    offset = gt_xyxy.new_tensor([tile_x, tile_y, tile_x, tile_y])
    local_boxes = clipped[keep] - offset
    return local_boxes, vis_mask[keep], keep


def visible_edge_l1_loss(
    pred_xyxy: torch.Tensor,
    target_xyxy: torch.Tensor,
    visible_mask: torch.Tensor,
    beta: float = 0.05,
) -> torch.Tensor:
    """Compute normalized Smooth L1 loss only over un-truncated (visible) edges."""
    if not len(pred_xyxy) or not visible_mask.any():
        return pred_xyxy.sum() * 0.0
    scale = (target_xyxy[:, 2:] - target_xyxy[:, :2]).clamp_min(1.0).repeat(1, 2)
    diff = F.smooth_l1_loss(pred_xyxy / scale, target_xyxy / scale, beta=beta, reduction="none")
    masked = diff * visible_mask.to(diff.dtype)
    return masked.sum() / visible_mask.sum().clamp_min(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, default=Path("labels.zip"))
    p.add_argument("--split", default="train")
    p.add_argument("--threshold", type=float, default=0.25)
    p.add_argument("--max-repeat", type=float, default=4.0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    result = compute_repeat_factors(args.labels, args.split, args.threshold, args.max_repeat)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = {k: v for k, v in result.items() if k != "image_factors"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
