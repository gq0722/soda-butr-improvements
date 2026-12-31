"""Four-arm training with the unchanged pilot sampler, optimizer recipe and evaluator."""

import gc
import json
from pathlib import Path
import shutil
import time

import torch
import torchvision

from aligned30.checkpoints import snapshot
from aligned30.models import training
from aligned30.protocol import data
from pilot.data import Views, schedule
from pilot.engine import probe, update
from pilot.evaluate import evaluate
from pilot.model import Pilot
from pilot.run import check_files
from soda_formal.base import criterion
from soda_formal.train import IMAGES, LABELS, PRE, make_loader, restore, save

from .model import MODES, ScaleChoice
from .protocol import (
    ARMS,
    MICRO,
    PROBE_STEPS,
    SEED,
    STEPS,
    TARGET,
    WORKERS,
    digest,
    read,
    require,
    verify_epoch,
    write_json,
)


def build(arm, weights=PRE, device="cuda", *, seed=SEED, interaction=None):
    # Attach the new interaction before constructing AdamW. The pre-existing
    # weights and the data/denoising RNG are identical across arms.
    torch.manual_seed(seed)
    model = Pilot("BUTR" if arm == "BUTR" else "Adapt", weights)
    if arm != "BUTR":
        model.interact = (
            ScaleChoice(model.interact, MODES[arm])
            if interaction is None
            else interaction(model.interact)
        )
    model.to(device)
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


class Paused(Exception):
    pass


def stop(root):
    return (root.parent / "STOP").exists()


def check_environment(cfg):
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "select one BF16 GPU")
    require(
        torch.cuda.get_device_name() == cfg["gpu"]
        and str(torch.__version__) == cfg["torch"]
        and str(torchvision.__version__) == cfg["tv"],
        "use original 4090 torch/torchvision environment",
    )
    free, total = torch.cuda.mem_get_info()
    print("GPU", cfg["gpu"], "free/total GiB", free / 2**30, total / 2**30)
    # The original 4090 drives a desktop. Leave headroom for its resident apps.
    require(free >= 17 * 2**30, "less than 17 GiB free; wait for an idle machine")
    torch.cuda.set_per_process_memory_fraction(0.75)
    torch.set_num_threads(2)
    if Path("/dev/shm").exists():
        require(shutil.disk_usage("/dev/shm").free >= 1024**3, "need 1 GiB shared memory")
    check_files()


def telemetry(block):
    result = {}
    if hasattr(block, "selector"):
        for k, p in [("selector", block.selector[-1].weight), ("context", block.context.weight)]:
            require(p.grad is not None, "detached selector gradient")
            result[k + "_grad_norm"] = float(p.grad.float().norm())
    if block.last_stats is not None:
        n, s, q, lo, hi, b, r = block.last_stats.double().tolist()
        result.update(alpha=0.5 + s / max(n, 1), p2_ratio=(r / max(b, 1e-30)) ** 0.5)
    return result


def validate(model, val, dest):
    if not hasattr(model, "interact"):
        return evaluate(model, val, MICRO, WORKERS, dest)
    block = model.interact
    sums = []

    def capture(module, inputs, output):
        sums.append(module.last_stats)

    hook = block.register_forward_hook(capture)
    block.observe = True
    try:
        result = evaluate(model, val, MICRO, WORKERS, dest)
        n, s, q, lo, hi, b, r = torch.stack(sums).double().sum(0).tolist()
        require(n > 0 and b > 0, "empty validation diagnostics")
        result["selection"] = dict(
            alpha_mean=0.5 + s / n,
            alpha_std=max(q / n - (s / n) ** 2, 0) ** 0.5,
            below_01=lo / n,
            above_09=hi / n,
            p2_residual_norm_ratio=(r / b) ** 0.5,
        )
        return result
    finally:
        hook.remove()
        block.observe = False
        block.last_stats = None


def epoch_run(root, arm, epoch, cfg, train, val, order, *, factory=None):
    dest = root / arm / f"e{epoch}"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "done.json").exists():
        verify_epoch(root, arm, epoch, cfg)
        print("VERIFIED_SKIP", arm, epoch)
        return
    if stop(root):
        raise Paused
    require(shutil.disk_usage(root).free > 2 * 2**30, "need 2 GiB free for next epoch")
    folder = dest.parent
    last = folder / "last.pt"
    snap = folder / f"epoch-{epoch:02d}.pt"
    src = next((p for p in (snap, last, folder / f"epoch-{epoch - 1:02d}.pt") if p.is_file()), None)
    key = dict(cfg, arm=arm)
    state = (factory or build)(arm)
    model, _, opt = state
    step = restore(src, model, opt, key, "cuda") if src else 0
    first, end = (epoch - 1) * STEPS, epoch * STEPS
    require(first <= step <= end and (not snap.exists() or step == end), "inconsistent checkpoint")
    path = dest / "progress.json"
    prior = read(path) if path.exists() else {}
    require(prior.get("step", first) <= step, "progress exceeds saved step, check checkpoint files")
    seconds = prior.get("train_seconds", 0.0)
    timings_ok = prior.get("step", first) == step and prior.get("timing_complete", True)
    diagnostics = prior.get("gradient_samples", {})
    print("EPOCH", arm, epoch, step, "->", end)
    torch.cuda.reset_peak_memory_stats()
    tic = time.monotonic()
    if step < end:
        for batch in make_loader(train, order[(step - first) * 16 :], WORKERS, 16):
            block = getattr(model, "interact", None)
            if block is not None:
                block.observe = step + 1 in (1, 10, 100, 500, end)
            record = update(state, batch, train.sizes, MICRO, step)
            step += 1
            if block is not None and block.observe:
                diagnostics[str(step)] = telemetry(block)
                block.observe = False
                block.last_stats = None
            pause = stop(root)
            if step % 100 == 0 or step == end or pause:
                save(last, model, opt, key, step, "cuda")
                progress = dict(
                    arm=arm,
                    epoch=epoch,
                    step=step,
                    train_seconds=seconds + time.monotonic() - tic,
                    timing_complete=timings_ok,
                    gradient_samples=diagnostics,
                    **record,
                )
                write_json(path, progress)
                print("SAVED", arm, epoch, step, round(progress["train_seconds"], 2))
            if pause and step < end:
                raise Paused
    require(step == end, "short epoch")
    if not snap.exists():
        snapshot(last, epoch)
    if stop(root):
        raise Paused
    progress = read(path) if path.exists() else {}
    tic = time.monotonic()
    report = validate(model, val, dest)
    report.update(
        config=key,
        epoch=epoch,
        step=step,
        eval_seconds=time.monotonic() - tic,
        train_seconds=progress.get("train_seconds") if timings_ok else None,
        peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
        params=sum(p.numel() for p in model.parameters()),
        gradient_samples=diagnostics,
        snapshot_sha256=digest(snap),
        prediction_sha256={g: digest(dest / f"predictions_{g}.json") for g in ("A", "S")},
    )
    write_json(dest / "done.json", report)
    print("EVAL_DONE", arm, epoch, report["metrics"]["A"], report.get("selection"))


def release():
    gc.collect()
    torch.cuda.empty_cache()


def train_all(root, cfg, probe_only=False):
    check_environment(cfg)
    sizes, tr, va = data()
    train, val = [Views(IMAGES, LABELS, sizes, names) for names in (tr, va)]
    require(len(train) == 72760 and len(val) == 11136, "manifest mismatch")
    blocks = train.blocks()
    first = schedule(blocks, SEED + 1)
    pending = sum(
        not (root / arm / f"e{e}" / "done.json").exists() for arm in ARMS for e in range(1, TARGET + 1)
    )
    require(shutil.disk_usage(root).free > (2 + 0.5 * pending) * 2**30, "insufficient output space")
    probes = []
    for arm in ARMS:
        if stop(root):
            raise Paused
        path = root / f"probe_{arm}.json"
        tag = dict(cfg, arm=arm, steps=PROBE_STEPS)
        if path.exists() and read(path)["key"] == tag and read(path)["headroom_ok"]:
            rec = read(path)
        else:
            rec = probe(build(arm), train, val, first, WORKERS, MICRO, PROBE_STEPS)
            rec["key"] = tag
            write_json(path, rec)
            release()
        print("PROBE", arm, json.dumps(rec))
        require(rec["headroom_ok"], "insufficient headroom; keep all four arms on the same protocol")
        probes.append(rec)
    for e in (3, TARGET):
        print(
            "TOTAL_HOURS_FROM_ZERO",
            e,
            [round(e * sum(r["planning_minutes"][i] for r in probes) / 60, 2) for i in (0, 1)],
        )
    if probe_only:
        print("CHOICE_PROBE_DONE")
        return
    for epoch in range(1, TARGET + 1):
        order = schedule(blocks, SEED + epoch)
        require(len(order) == 16 * STEPS, "invalid order")
        for arm in ARMS:
            epoch_run(root, arm, epoch, cfg, train, val, order)
            release()
    print("TRAINING_COMPLETE", TARGET * len(ARMS))
