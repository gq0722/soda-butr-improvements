"""Shared cross-tile pairing, geometry controls, and NMS/COCO formatting."""
from __future__ import annotations

import torch

try:
    from torchvision.ops import batched_nms as _tv_batched_nms
    from torchvision.ops import box_iou as _tv_box_iou
except ImportError:  # pragma: no cover - fallback for lightweight local environments
    _tv_batched_nms = None
    _tv_box_iou = None


DEFAULT_CLASSES = [
    "people",
    "rider",
    "bicycle",
    "motor",
    "vehicle",
    "traffic-sign",
    "traffic-light",
    "traffic-camera",
    "warning-cone",
]


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Compute pairwise IoU between two [N, 4] and [M, 4] xyxy tensors."""
    if _tv_box_iou is not None:
        return _tv_box_iou(boxes1, boxes2)
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp_min(0) * (boxes1[:, 3] - boxes1[:, 1]).clamp_min(0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp_min(0) * (boxes2[:, 3] - boxes2[:, 1]).clamp_min(0)
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp_min(0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - inter
    return torch.where(union > 0, inter / union.clamp_min(1e-12), torch.zeros_like(inter))


def batched_nms(
    boxes: torch.Tensor, scores: torch.Tensor, idxs: torch.Tensor, iou_threshold: float
) -> torch.Tensor:
    """Class-aware NMS returning indices sorted by descending score."""
    if _tv_batched_nms is not None:
        return _tv_batched_nms(boxes, scores, idxs, iou_threshold)
    if len(boxes) == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    max_coord = boxes.max().clamp_min(1.0)
    offsets = idxs.to(boxes.dtype) * (max_coord + 1.0)
    shifted = boxes + offsets[:, None]
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou(shifted[i : i + 1], shifted[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]
    return torch.stack(keep) if keep else torch.empty((0,), dtype=torch.long, device=boxes.device)


def box_size_xyxy(box: torch.Tensor) -> torch.Tensor:
    """Return [w, h, w, h] clamped to at least 1 px for normalization."""
    return (box[:, 2:] - box[:, :2]).clamp_min(1).repeat(1, 2)


def prepare_pairs(
    groups: list[torch.Tensor],
    coords: list[tuple[int, int]],
    tile_size: int = 800,
    min_score: float = 0.02,
    min_pair_iou: float = 0.35,
) -> torch.Tensor:
    """Choose mutual class-compatible neighbours across overlapping tiles."""
    candidates = []
    offsets = []
    total = 0
    for rows in groups:
        offsets.append(total)
        total += len(rows)
    for i, (x, y) in enumerate(coords):
        for j, (u, v) in enumerate(coords[:i]):
            if abs(x - u) >= tile_size or abs(y - v) >= tile_size:
                continue
            common = [max(x, u), max(y, v), min(x, u) + tile_size, min(y, v) + tile_size]
            indices = []
            for rows in (groups[i], groups[j]):
                if len(rows) == 0:
                    indices.append(torch.empty((0,), dtype=torch.long, device=rows.device))
                    continue
                center = (rows[:, :2] + rows[:, 2:4]) / 2
                valid = (center >= center.new_tensor(common[:2])).all(1)
                valid &= (center <= center.new_tensor(common[2:])).all(1)
                indices.append(torch.where(valid & (rows[:, 4] >= min_score))[0])
            a, b = indices
            if not len(a) or not len(b):
                continue
            p, q = groups[i][a], groups[j][b]
            overlap = box_iou(p[:, :4], q[:, :4]).nan_to_num()
            overlap.masked_fill_(p[:, 5, None] != q[None, :, 5], 0)
            quality, near = overlap.max(1)
            mutual = overlap.argmax(0)[near] == torch.arange(len(a), device=overlap.device)
            for k in torch.where(mutual & (quality >= min_pair_iou))[0].tolist():
                candidates.append((float(quality[k]), i, int(a[k]), j, int(b[near[k]])))
    used = set()
    pairs = []
    for _, i, a, j, b in sorted(candidates, reverse=True):
        left, right = offsets[i] + a, offsets[j] + b
        if left in used or right in used:
            continue
        used.update((left, right))
        if groups[j][b, 4] > groups[i][a, 4]:
            left, right = right, left
            i, j = j, i
        pairs.append((left, right, *coords[i], *coords[j]))
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 6)


def cross_tile_edges(
    rows: torch.Tensor, pairs: torch.Tensor, width: int, height: int, tile_size: int = 800
):
    """Yield (box, boundary_distances, internal_edge_mask) for both views in each pair."""
    for view in range(2):
        box = rows[pairs[:, view], :4]
        origin = pairs[:, 2 + 2 * view : 4 + 2 * view].to(box.device)
        end = origin + tile_size
        internal = torch.cat(
            (origin > 0, end < end.new_tensor([width, height])), dim=1
        )
        distance = torch.cat((box[:, :2] - origin, end - box[:, 2:]), dim=1)
        yield box, distance, internal


def geometry_controls(
    rows: torch.Tensor,
    pairs: torch.Tensor,
    width: int,
    height: int,
    sweep: bool = False,
    tile_size: int = 800,
) -> dict[str, torch.Tensor]:
    """Compute cross-tile box combination rules A, M, V, S (and optionally V2, V4, P)."""
    (first, d1, internal1), (second, d2, internal2) = cross_tile_edges(
        rows, pairs, width, height, tile_size=tile_size
    )
    mean = (first + second) / 2

    def hard_rule(tolerance: float, fallback: torch.Tensor) -> torch.Tensor:
        near_first = internal1 & (d1 <= tolerance)
        near_second = internal2 & (d2 <= tolerance)
        moved = torch.where(near_first & ~near_second, second, fallback)
        moved = torch.where(near_second & ~near_first, first, moved)
        valid = (moved[:, 2:] > moved[:, :2]).all(1, keepdim=True)
        return torch.where(valid, moved, fallback)

    relative_margin = box_size_xyxy(mean) / 2
    w1 = torch.where(internal1, (d1 / relative_margin).clamp(0, 1), 1.0)
    w2 = torch.where(internal2, (d2 / relative_margin).clamp(0, 1), 1.0)
    total = w1 + w2
    soft = torch.where(total > 0, (w1 * first + w2 * second) / total.clamp_min(1e-6), mean)
    valid_soft = (soft[:, 2:] > soft[:, :2]).all(1, keepdim=True)

    boxes = {
        "A": first,
        "M": mean,
        "V": hard_rule(1.0, mean),
        "S": torch.where(valid_soft, soft, mean),
    }
    if sweep:
        boxes.update(
            V2=hard_rule(2.0, mean),
            V4=hard_rule(4.0, mean),
            P=hard_rule(1.0, first),
        )
    return boxes


def apply_group_and_nms(
    rows: torch.Tensor,
    pairs: torch.Tensor,
    group: str,
    group_boxes: dict[str, torch.Tensor] | None,
    width: int,
    height: int,
    num_classes: int = 9,
    nms_iou: float = 0.5,
    max_per_class: int = 100,
) -> list[dict]:
    """Update representative boxes, run class-aware NMS, and cap per class."""
    if not len(rows):
        return []
    det = rows.clone()
    if len(pairs) and group_boxes and group in group_boxes and group != "A":
        updated = group_boxes[group].clone()
        updated[:, 0::2].clamp_(0, width)
        updated[:, 1::2].clamp_(0, height)
        det[pairs[:, 0], :4] = updated
    kept = det[batched_nms(det[:, :4], det[:, 4], det[:, 5].long(), nms_iou)]
    results = []
    for c in range(num_classes):
        subset = kept[kept[:, 5] == c][:max_per_class]
        for l, t, r, b, s, _ in subset.tolist():
            results.append(
                {
                    "category_id": c + 1,
                    "bbox": [l, t, r - l, b - t],
                    "score": float(s),
                }
            )
    return results
