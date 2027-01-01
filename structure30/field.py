"""Passive measurements at visible target centers. Never called during training."""

from contextlib import contextmanager
from itertools import groupby
from zipfile import ZipFile

import torch

from soda_formal.data import boxes_for, crop_target, require


def positions(ds):
    result = []
    with ZipFile(ds.paths[1]) as z:
        for name, records in groupby(ds.rows, key=lambda row: row[0]):
            w, h = ds.sizes[name]
            boxes, cats = boxes_for(z.read(f"labels/train/{name}.txt"), w, h)
            for _, x, y in records:
                target = crop_target(boxes, cats, w, h, x, y)
                result.append(
                    (target["boxes"][:, :2], target["original_area"], target["labels"])
                )
    return result


def field_summary(observations):
    merged = torch.cat(observations)
    area, pred, truth, correct, fg = merged[:, :5].T
    result = {}
    for name, mask in (
        ("tiny", area <= 144),
        ("small", (area > 144) & (area <= 400)),
        ("larger", area > 400),
    ):
        if mask.any():
            region = merged[mask, 5:]
            result[name] = dict(
                views=int(mask.sum()),
                mae_log2=float((pred[mask] - truth[mask]).abs().mean()),
                fixed12_mae_log2=float(truth[mask].abs().mean()),
                mean_center_score=float(fg[mask].mean()),
                category_accuracy=float(correct[mask].mean()),
                dilation_1_2_4=region.mean(0).tolist(),
                weight_std=region.std(0, unbiased=False).tolist(),
            )
    return result


@contextmanager
def observe_field(model, ds, epoch):
    report = {}
    if epoch not in (5, 10) or not hasattr(model, "scale_write"):
        yield report
        return
    labels = positions(ds)
    offset = 0
    outputs = []
    pending = None

    def retain(module, inputs, output):
        nonlocal pending
        pending = output[1].detach()

    @torch.no_grad()
    def after_prediction(module, inputs, predictions):
        # Observe the field only after the network has returned all its boxes/logits.
        nonlocal pending, offset
        raw = pending
        pending = None
        n, _, h, w = raw.shape
        sub = labels[offset : offset + n]
        offset += n
        b, area, cls = map(torch.cat, zip(*sub))
        if not len(b):
            return
        batch = torch.cat([torch.full_like(r[1], i) for i, r in enumerate(sub)])
        x, y = (b * b.new_tensor([w, h])).long().unbind(1)
        val = raw[batch, :, y.clamp(0, h - 1), x.clamp(0, w - 1)].float().cpu()
        score, extent = val[:, 0].sigmoid(), val[:, 1]
        truth = 0.5 * torch.log2(area.float() / 144)
        hit = (val[:, 2:].argmax(1) == cls).float()
        weights = (
            -0.8 * (extent[:, None] - val.new_tensor([-1.0, 0.5, 2.0])).square()
        ).softmax(1)
        outputs.append(
            torch.cat(
                [torch.stack([area.float(), extent, truth, hit, score], 1), weights], 1
            )
        )

    h1 = model.scale_write.register_forward_hook(retain)
    h2 = model.register_forward_hook(after_prediction)
    try:
        yield report
        require(offset == len(ds), "missing scale observations")
        report.update(field_summary(outputs))
        require(report["tiny"]["views"] == 1067, "incorrect tiny-view count")
        report["applied"] = model.arm != "Aux"
    finally:
        h1.remove()
        h2.remove()
