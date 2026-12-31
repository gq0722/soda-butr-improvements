"""Split trained weights from run-time spatial variation, with no model fitting."""

import itertools
import json
import os
import time

import numpy as np
import torch

from aligned30.paired import ap, events
from choice.protocol import MICRO, WORKERS, STEPS, require, read, digest, write_json
from choice.report import draws_for
from cross_tile_geometry import DEFAULT_CLASSES
from diagnose.run import compare_metrics
from pilot.evaluate import infer, fuse
from pilot.model import Pilot
from soda_formal.evaluate import metrics
from soda_formal.train import make_loader
from .model import FrozenGate
from .prior import contrast

MODES = ("native", "tile", "global", "half")


def tiny_ap(gt, path, expected):
    # No support is reported as missing, never as zero for a rare category.
    cats = iter(events(gt, read(path))[1])
    ones = np.ones(len(gt["images"]), dtype=int)
    rows = {}
    for k, name in enumerate(DEFAULT_CLASSES, 1):
        boxes = [r for r in gt["annotations"] if r["category_id"] == k and r["area"] <= 144]
        rows[name] = dict(
            count=len(boxes),
            images=len({r["image_id"] for r in boxes}),
            ap=float(ap([next(cats)], ones)) if boxes else None,
        )
    vals = [r["ap"] for r in rows.values() if r["count"]]
    require(abs(np.mean(vals) - expected) < 0.001, "per-class tiny AP mismatch")
    return rows


def load(snapshot, record):
    require(digest(snapshot) == record["snapshot_sha256"], "wrong LocalGate e5 checkpoint")
    state = torch.load(snapshot, map_location="cpu", weights_only=True)
    require(state["config"] == record["config"] and state["step"] == 5 * STEPS, "checkpoint mismatch")
    model = Pilot("Adapt")
    model.interact = FrozenGate(model.interact, record["selection"]["alpha_mean"])
    model.load_state_dict(state["model"], strict=True)
    return model.eval().requires_grad_(False)


def observe(alpha, targets):
    # Lookup occurs after detection, and cannot affect the predicted boxes.
    out = []
    _, _, h, w = alpha.shape
    for j, t in enumerate(targets):
        if not len(t["boxes"]):
            continue
        xy = t["boxes"][:, :2]
        x, y = (xy * xy.new_tensor([w, h])).long().unbind(-1)
        a = alpha[j, 0, y.clamp(0, h - 1), x.clamp(0, w - 1)]
        area = t["full_wh"].prod(1)
        out.extend(zip(area.tolist(), a.tolist()))
    return out


def grouped(observed):
    rows = {}
    for lo, hi, k in [(0, 144, "tiny"), (144, 400, "small"), (400, float("inf"), "larger")]:
        vals = [a for area, a in observed if lo < area <= hi]
        if vals:
            rows[k] = dict(
                views=len(vals),
                mean=float(np.mean(vals)),
                std=float(np.std(vals)),
                p10_p50_p90=np.percentile(vals, [10, 50, 90]).tolist(),
            )
    return rows


@torch.no_grad()
def evaluate(model, ds, gt, folder, mode, device="cuda", workers=WORKERS):
    model.interact.rule = mode
    selected = []
    results = {"A": [], "S": []}

    def rows():
        for batch in make_loader(ds, range(len(ds)), workers, MICRO):
            raw = infer(model, batch, ds.sizes, device)
            if mode == "native":
                selected.extend(observe(model.interact.last.cpu(), batch[2]))
            model.interact.last = None
            for (n, x, y), v in zip(batch[-1], raw):
                w, h = ds.sizes[n]
                v[:, :4] += v.new_tensor([x, y, x, y])
                v[:, 0:4:2].clamp_(0, w)
                v[:, 1:4:2].clamp_(0, h)
                ok = (v[:, 4] >= 0.02) & (v[:, 2:4] > v[:, :2]).all(1)
                yield n, (x, y), v[ok]

    seen = []
    for name, items in itertools.groupby(rows(), lambda item: item[0]):
        seen.append(name)
        _, coords, parts = zip(*items)
        sets, _ = fuse(parts, coords, *ds.sizes[name], False)
        for rule in results:
            results[rule].extend(dict(v, image_id=int(name)) for v in sets[rule])
    require(seen == list(ds.names) and len(seen) == len(gt["images"]), "incomplete validation set")
    path = folder / "predictions_A.json"
    tmp = folder / "pending.json"
    tmp.write_text(json.dumps(results["A"], separators=(",", ":"), allow_nan=False), encoding="utf8")
    os.replace(tmp, path)
    return dict(
        rule=mode,
        metrics={k: metrics(gt, v) for k, v in results.items()},
        sha=digest(path),
        foreground=grouped(selected),
    )


def replay(source, folder, ref, cfg, ds, gt, counts, pause):
    folder.mkdir(parents=True, exist_ok=True)
    record = ref["epochs"]["5"]["LocalGate"]
    key = dict(cfg, checkpoint=record["snapshot_sha256"])
    draws, records, scores = {}, {}, {}
    model = None
    for mode in MODES:
        pause()
        dest = folder / mode
        dest.mkdir(exist_ok=True)
        path = dest / "done.json"
        if path.exists():
            r = read(path)
        else:
            if model is None:
                require(ds is not None, "missing replay outputs")
                model = load(source / "LocalGate" / "epoch-05.pt", record).cuda()
            torch.cuda.reset_peak_memory_stats()
            tic = time.monotonic()
            r = evaluate(model, ds, gt, dest, mode)
            r.update(
                config=key,
                seconds=time.monotonic() - tic,
                peak_GiB=torch.cuda.max_memory_reserved() / 2**30,
            )
            if mode == "native":
                write_json(dest / "replay_check.json", r)
                compare_metrics(r["metrics"], record["metrics"], 0.02)
            write_json(path, r)
        require(
            r["config"] == key and r["rule"] == mode and digest(dest / "predictions_A.json") == r["sha"],
            "incompatible or modified replay",
        )
        if mode == "native":
            compare_metrics(r["metrics"], record["metrics"], 0.02)
        draws[mode], curve, _ = draws_for(folder, 5, mode, dest, r, gt, counts)
        records[mode] = dict(r, curve=curve)
        scores[mode] = r["metrics"]["A"]
        print("REPLAY_OK", mode, scores[mode])
    return dict(modes=records, pairs=[contrast("native", k, draws, scores) for k in MODES[1:]])
