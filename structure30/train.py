"""Train and resume separate arms, keep every checkpoint and never upload raw predictions."""

import time
import shutil
from collections import defaultdict

import torch
from aligned30.models import training
from aligned30.checkpoints import snapshot
from aligned30.protocol import data
from choice.train import release, check_environment
from choice.protocol import immutable, verify_epoch, read
from pilot.engine import update, probe
from pilot.evaluate import evaluate
from soda_formal.base import criterion
from soda_formal.data import digest, require
from soda_formal.train import (
    make_loader,
    restore,
    save,
    write_json,
    PRE,
    IMAGES,
    LABELS,
)
from .model import StructuralBUTR
from .field import observe_field
from .data import StudyViews, order, MICRO, EFFECTIVE, coverage
from .plan import protocol, STEPS, Pause, Limit

WORKERS = 4
PROBE_STEPS = 50


def make_state(arm, seed, device="cuda", weights=PRE):
    model = StructuralBUTR(arm, weights=weights, seed=seed).to(device)
    training(model)
    groups = [
        list(model.backbone.parameters()),
        [p for n, p in model.named_parameters() if not n.startswith("backbone.")],
    ]
    opt = torch.optim.AdamW(
        [dict(params=g, lr=lr) for g, lr in zip(groups, (2e-5, 2e-4))],
        weight_decay=0.000065,
        fused=device == "cuda",
    )
    torch.manual_seed(seed)
    return model, criterion().to(device), opt


def setup(out):
    cfg = protocol(44)
    check_environment(cfg)
    sizes, tr, va = data()
    ds, dev = [StudyViews(IMAGES, LABELS, sizes, n) for n in (tr, va)]
    require(
        len(ds) == 72760
        and len(dev) == 11136
        and ds.order_sha == cfg["train_layout"]
        and dev.order_sha == cfg["dev_layout"],
        "spatial layout changed",
    )
    path = out / "coverage.json"
    if not path.exists():
        write_json(path, dict(train=coverage(ds), dev=coverage(dev)))
    cov = read(path)
    require(
        cov["dev"]["center_visible_boxes"] == 287
        and cov["train"]["tiny_boxes"] == 3340,
        "peer visibility check failed",
    )
    print("LAYOUT_OK", cov)
    return ds, dev


def probes(out, ds, dev, clock):
    # Test the base and all modules together. Every other arm is a strict subgraph.
    for arm in ("R", "ABC"):
        path = out / f"probe-{arm}.json"
        key = dict(protocol(44), arm=arm, steps=PROBE_STEPS)
        if not path.exists():
            clock.guard(300)
            seq = order(len(ds), 44, 1)
            out_data = probe(
                make_state(arm, 44), ds, dev, seq, WORKERS, MICRO, PROBE_STEPS
            )
            out_data["key"] = key
            write_json(path, out_data)
            release()
        rec = read(path)
        require(
            rec["key"] == key and rec["headroom_ok"],
            "probe incompatible or memory headroom insufficient",
        )
        print(
            "PROBE_OK",
            arm,
            "sec/step",
            rec["seconds_per_update"],
            "reserved GiB",
            rec["reserved_GiB"],
            "epoch_minutes",
            rec["raw_epoch_minutes"],
        )


def diagnostics(model):
    data = defaultdict(list)
    for name, row in model.observations:
        data[name].append(row)
    model.observations.clear()
    grads = {}
    keys = (
        "scale_write.field.weight",
        "scale_write.p2.weight",
        "scale_write.p3.weight",
        "edge_read.score.2.weight",
        "edge_read.box.2.weight",
        "peer_read.value.2.weight",
        "peer_read.reliability.2.weight",
    )
    for name, p in model.named_parameters():
        if name in keys and p.grad is not None:
            grads[name] = float(p.grad.detach().float().norm().item())
    return dict(norms=grads, observed=dict(data))


def load_eval(arm, seed, row, pt, device="cuda"):
    require(digest(pt) == row["snapshot_sha256"], "snapshot checksum")
    obj = torch.load(pt, map_location="cpu", weights_only=True)
    require(
        obj["config"] == row["config"] == dict(protocol(seed), arm=arm)
        and obj["step"] == row["step"],
        "wrong snapshot",
    )
    m = StructuralBUTR(arm, seed=seed)
    m.load_state_dict(obj["model"], strict=True)
    return m.eval().requires_grad_(False).to(device)


def root_for(out, seed):
    return out / f"seed{seed}-m8"


def evaluate_and_store(dest, model, dev, key, epoch, snap, progress, clock):
    clock.guard(300)
    model.observe = False
    model.observations.clear()
    t = time.monotonic()
    with observe_field(model, dev, epoch) as scale_audit:
        row = evaluate(model, dev, MICRO, WORKERS, dest)
    if scale_audit:
        row["scale_by_visible_view"] = scale_audit
    row.update(
        config=key,
        epoch=epoch,
        step=epoch * STEPS,
        eval_seconds=time.monotonic() - t,
        train_seconds=progress.get("train_seconds")
        if progress.get("complete")
        else None,
        peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
        params=sum(p.numel() for p in model.parameters()),
        diagnostics=progress.get("diagnostics", {}),
        snapshot_sha256=digest(snap),
        prediction_sha256={
            k: digest(dest / f"predictions_{k}.json") for k in ("A", "S")
        },
    )
    require(row["images"] == 512 and row["tiles"] == 11136, "incomplete evaluation")
    write_json(dest / "done.json", row)
    print("EVAL_DONE", key["seed"], key["arm"], epoch, row["metrics"]["A"])


def epoch_run(out, seed, arm, epoch, ds, dev, clock):
    root = root_for(out, seed)
    cfg = protocol(seed)
    root.mkdir(parents=True, exist_ok=True)
    immutable(root / "config.json", cfg)
    folder = root / arm
    dest = folder / f"e{epoch}"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "done.json").exists():
        verify_epoch(root, arm, epoch, cfg)
        print("VERIFIED_SKIP", seed, arm, epoch)
        return
    clock.guard(300)
    require(shutil.disk_usage(out).free > 3 * 2**30, "low output disk")
    key = dict(cfg, arm=arm)
    first, end = (epoch - 1) * STEPS, epoch * STEPS
    snap = folder / f"epoch-{epoch:02d}.pt"
    last = folder / "last.pt"
    src = next(
        (p for p in (snap, last, folder / f"epoch-{epoch - 1:02d}.pt") if p.is_file()),
        None,
    )
    state = make_state(arm, seed)
    m, _, opt = state
    step = restore(src, m, opt, key, "cuda") if src else 0
    require(
        first <= step <= end and (not snap.exists() or step == end),
        "inconsistent model step",
    )
    path = dest / "progress.json"
    prior = read(path) if path.exists() else {}
    require(prior.get("step", first) <= step, "progress ahead of checkpoint")
    complete = prior.get("step", first) == step and prior.get("complete", True)
    secs = prior.get("train_seconds", 0.0)
    logs = prior.get("diagnostics", {})
    print("EPOCH", seed, arm, epoch, step, "to", end)
    torch.cuda.reset_peak_memory_stats()
    tic = time.monotonic()
    if step < end:
        seq = order(len(ds), seed, epoch)
        require(len(seq) == STEPS * EFFECTIVE, "epoch length")
        for batch in make_loader(
            ds, seq[(step - first) * EFFECTIVE :], WORKERS, EFFECTIVE
        ):
            m.observe = step + 1 in (1, 10, 100, 500, first + 50, end)
            record = update(state, batch, ds.sizes, MICRO, step)
            step += 1
            if m.observe:
                logs[str(step)] = diagnostics(m)
                m.observe = False
            interrupt = None
            if step % 25 == 0 or step == end:
                try:
                    clock.guard(100)
                except (Pause, Limit) as exc:
                    interrupt = exc
            if step % 100 == 0 or step == end or interrupt:
                save(last, m, opt, key, step, "cuda")
                progress = dict(
                    seed=seed,
                    arm=arm,
                    epoch=epoch,
                    step=step,
                    train_seconds=secs + time.monotonic() - tic,
                    complete=complete,
                    diagnostics=logs,
                    **record,
                )
                write_json(path, progress)
                print(
                    "SAVED",
                    seed,
                    arm,
                    epoch,
                    step,
                    round(progress["train_seconds"], 1),
                    "remaining_h",
                    round(clock.remaining() / 3600, 2),
                )
            if interrupt and step < end:
                raise interrupt
    require(step == end, "short epoch")
    if not snap.exists():
        snapshot(last, epoch)
    progress = read(path) if path.exists() else {}
    if not complete:
        progress["complete"] = False
    evaluate_and_store(dest, m, dev, key, epoch, snap, progress, clock)


def ablation(out, seed, arm, mode, dev, clock):
    """Same e5 weights, same tiles and budget policy. Change exactly one mechanism during inference."""
    root = root_for(out, seed)
    epoch = 5
    row = verify_epoch(root, arm, epoch, protocol(seed))
    dest = root / (arm + "_" + mode) / "e5"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "done.json"
    key = dict(row["config"], intervention=mode)
    if not path.exists():
        clock.guard(300)
        m = load_eval(arm, seed, row, root / arm / "epoch-05.pt")
        m.intervention = mode
        start = time.monotonic()
        rec = evaluate(m, dev, MICRO, WORKERS, dest)
        rec.update(
            config=key,
            step=5 * STEPS,
            epoch=5,
            eval_seconds=time.monotonic() - start,
            snapshot_sha256=row["snapshot_sha256"],
            prediction_sha256={
                k: digest(dest / f"predictions_{k}.json") for k in ("A", "S")
            },
        )
        write_json(path, rec)
    r = read(path)
    require(
        r["config"] == key
        and r["images"] == 512
        and r["tiles"] == 11136
        and r["snapshot_sha256"] == row["snapshot_sha256"],
        "bad replay",
    )
    for g in ("A", "S"):
        require(
            digest(dest / f"predictions_{g}.json") == r["prediction_sha256"][g],
            "changed replay",
        )
    print("REPLAY", seed, arm, mode, r["metrics"]["A"])
    return r
