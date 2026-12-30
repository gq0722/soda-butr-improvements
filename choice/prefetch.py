"""Optional transfer-only adapter for the frozen 502fcce experiment.

The original train/update, data ordering, microbatch boundaries, model and
checkpoint readers stay unchanged. Only the training loader is substituted.
"""

from contextlib import contextmanager
from pathlib import Path
from time import monotonic
import gc

import torch

# Preserve the COCO import order in choice.chain.
from . import chain, train
from pilot.data import matches
from .protocol import ARMS, MICRO, STEPS, TARGET, SEED, WORKERS, read, require, write_json, digest

BASE_LOADER = train.make_loader
CPU_FIELDS = {"source", "original_row"}
TRIAL_STEPS = 40
WARMUP = 5
MIN_GAIN = 0.03


def stage(batch, stream):
    images, flags, targets, metadata = batch

    def copy(t):
        return t.to("cuda", non_blocking=True)

    with torch.cuda.stream(stream):
        # The original adjacent-view matching expects two CPU ID arrays.
        gpu = (
            copy(images),
            copy(flags),
            [{k: v if k in CPU_FIELDS else copy(v) for k, v in row.items()} for row in targets],
            metadata,
        )
        ready = stream.record_event()
    return ready, gpu


def consume(item):
    event, batch = item
    cur = torch.cuda.current_stream()
    cur.wait_event(event)
    images, flags, targets, _ = batch
    images.record_stream(cur)
    flags.record_stream(cur)
    for row in targets:
        for k, t in row.items():
            if k not in CPU_FIELDS:
                t.record_stream(cur)
    return batch


def ahead(ds, order, workers, pack=16):
    require(pack == 16 and MICRO == 8, "expected unchanged 8+8")
    loader = BASE_LOADER(ds, order, workers, pack)
    # Torch reads pin_memory when the loader iterator is created.
    loader.pin_memory = True
    stream = torch.cuda.Stream()
    current = None
    try:
        for cpu in loader:
            queued = stage(cpu, stream)
            if current is not None:
                yield consume(current)
            current = queued
        if current is not None:
            yield consume(current)
    finally:
        stream.synchronize()


def verify(data, order):
    # Test all fields, including empty annotations and the last prefetched batch.
    original = BASE_LOADER(data, order[:32], 0, 16)
    prefetched = ahead(data, order[:32], 0, 16)
    for a, b in zip(original, prefetched, strict=True):
        for x, y in zip(a[:2], b[:2]):
            require(x.dtype == y.dtype and torch.equal(x, y.cpu()), "image or flags changed")
        require([tuple(t) for t in a[-1]] == [tuple(t) for t in b[-1]], "tile order changed")
        for left, right in zip(a[2], b[2], strict=True):
            require(left.keys() == right.keys(), "annotation schema changed")
            for k, v in left.items():
                require(
                    v.dtype == right[k].dtype and torch.equal(v, right[k].cpu()), "target changed " + k
                )
        for i in (0, 8):
            require(matches(a[2][i : i + 8]) == matches(b[2][i : i + 8]), "paired views changed")


def trial(arm, fast, data, order, root):
    state = train.build(arm)
    loader = ahead if fast else BASE_LOADER
    torch.cuda.reset_peak_memory_stats()
    ticks = TRIAL_STEPS + WARMUP
    start = None
    queries = 0
    # Keep two reserve batches so worker teardown is outside the timing window.
    batches = iter(loader(data, order[: 16 * (ticks + 2)], WORKERS, 16))
    for step in range(ticks):
        batch = next(batches)
        if train.stop(root):
            raise train.Paused
        if step == WARMUP:
            torch.cuda.synchronize()
            start = monotonic()
        rec = train.update(state, batch, data.sizes, MICRO, step)
        queries += rec["mean_queries"]
    torch.cuda.synchronize()
    require(start is not None and step + 1 == ticks, "short calibration")
    seconds = (monotonic() - start) / TRIAL_STEPS
    free, total = torch.cuda.mem_get_info()
    return dict(
        arm=arm,
        prefetch=fast,
        seconds=seconds,
        tiles_per_second=16 / seconds,
        mean_queries=queries / ticks,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        final_free=free / 2**30,
        total=total / 2**30,
    )


def decide(trials, remaining, elapsed):
    rows = {(t["arm"], t["prefetch"]): t for t in trials}
    base = [rows[a, False]["seconds"] for a in ("Size", "SemGate")]
    fast = [rows[a, True]["seconds"] for a in ("Size", "SemGate")]
    gain = 1 - sum(fast) / sum(base)
    saved = (sum(base) - sum(fast)) / 2 * remaining
    ok = all(
        t["reserved"] < 0.7 * t["total"] and t["allocated"] < 0.68 * t["total"] and t["final_free"] >= 3
        for t in trials
        if t["prefetch"]
    )
    stable = all(b < a for a, b in zip(base, fast))
    return dict(
        enabled=bool(ok and stable and gain >= MIN_GAIN and saved > elapsed + 60),
        gain=gain,
        projected_seconds_saved=saved,
        both_faster=stable,
        headroom=ok,
    )


def position(root):
    steps = {}
    for arm in ARMS:
        n = 0
        for epoch in range(1, TARGET + 1):
            dest = root / arm / f"e{epoch}"
            if (dest / "done.json").is_file():
                n = epoch * STEPS
            elif (dest / "progress.json").is_file():
                n = read(dest / "progress.json")["step"]
                break
            else:
                break
        steps[arm] = n
    return steps


def calibrate(root, cfg):
    start = monotonic()
    path = root / "prefetch.json"
    key = dict(adapter=digest(Path(__file__)), config=cfg)
    if path.is_file():
        old = read(path)
        require(old["key"] == key, "different prefetch implementation, use original choice/start.sh")
        return old
    steps = position(root)
    remaining = len(ARMS) * TARGET * STEPS - sum(steps.values())
    info = dict(key=key, initial_steps=steps, remaining_updates=remaining, enabled=False, trials=[])
    if remaining < 12000:
        info["reason"] = "too little work left for a useful calibration"
    else:
        train.check_environment(cfg)
        sizes, tr, _ = train.data()
        data = train.Views(train.IMAGES, train.LABELS, sizes, tr)
        order = train.schedule(data.blocks(), SEED + 1)
        verify(data, order)
        # Two representative arms in opposite order. No checkpoint is loaded,
        # replaced or saved by the disposable calibrations.
        for arm in ("Size", "SemGate"):
            for fast in (False, True) if arm == "Size" else (True, False):
                row = trial(arm, fast, data, order, root)
                info["trials"].append(row)
                print("IO_TRIAL", row, flush=True)
                train.release()
        info.update(decide(info["trials"], remaining, monotonic() - start))
    info["elapsed_seconds"] = monotonic() - start
    write_json(path, info)
    return info


@contextmanager
def use_loader(enabled):
    # Local adapter around the unchanged training loop. No change to the
    # independent functions in pilot.engine (original probes) or pilot.evaluate.
    prev = train.make_loader
    try:
        if enabled:
            train.make_loader = ahead
        yield
    finally:
        train.make_loader = prev


def selected(root, cfg, probe_only):
    try:
        rec = calibrate(root, cfg)
    except torch.cuda.OutOfMemoryError:
        rec = None
    if rec is None:
        gc.collect()
        torch.cuda.empty_cache()
        print("IO_TRIAL_OOM: keep standard loader")
        rec = dict(
            enabled=False,
            reason="calibration OOM",
            initial_steps=position(root),
            key=dict(adapter=digest(Path(__file__)), config=cfg),
        )
        write_json(root / "prefetch.json", rec)
    print("IO_DECISION", rec, flush=True)
    if train.stop(root):
        raise train.Paused
    with use_loader(rec["enabled"]):
        train.train_all(root, cfg, probe_only=probe_only)


def main():
    original_train, original_collect = chain.train_all, chain.collect

    def include_io(root, cfg, old):
        result = original_collect(root, cfg, old)
        file = root / "prefetch.json"
        if file.exists():
            result["input_transfer"] = read(file)
        return result

    try:
        chain.train_all = selected
        chain.collect = include_io
        chain.main()
    finally:
        chain.train_all, chain.collect = original_train, original_collect


if __name__ == "__main__":
    main()
