"""Planned follow-up to the frozen seed-42 scale choice experiment."""

import argparse
from pathlib import Path
import hashlib
import shutil
import sys
from functools import partial

# Import the original pycocotools scorer before the detector registry.
from aligned30.paired import ground_truth
from choice import train
from choice.chain import lock
from choice.prior import weights, contrast
from choice.protocol import (
    config,
    verify_epoch,
    immutable,
    digest as digest_file,
    read,
    write_json,
    require,
    STEPS,
    MICRO,
    WORKERS,
    PROBE_STEPS,
)
from choice.report import draws_for
from pilot.data import Views, schedule
from .prior import archive, recover, paired_summary, SOURCE, SEEDS, CONFIRM, ARMS
from .model import CenterGate
from .replay import replay, tiny_ap, MODES
from .delivery import FROZEN, FIRST, FINAL, CENTER, NAMES, output, status, send

HERE = Path(__file__).resolve().parent


def protocol(seed):
    cfg = config()
    deps = sorted(HERE.glob("*.py")) + [
        HERE.parent / "choice" / "report.py",
        HERE.parent / "diagnose" / "run.py",
    ]
    raw = b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in deps)
    return dict(
        cfg,
        protocol="replication-v1 / pilot30-v1 / fastdev512 converted / no EMA",
        seed=seed,
        replication=hashlib.sha256(raw).hexdigest(),
    )


def factory(arm, seed):
    return train.build(arm, seed=seed, interaction=CenterGate if arm == "CenterGate" else None)


def pending(out, seed, arm):
    return sum(not (out / f"seed{seed}-m8" / arm / f"e{e}" / "done.json").is_file() for e in range(1, 6))


def pause(out):
    if (out / "STOP").exists():
        raise train.Paused


def probes(out, arms, seed, ds, val, blocks):
    first = schedule(blocks, seed + 1)
    for arm in arms:
        pause(out)
        path = out / f"probe_{arm}.json"
        tag = dict(protocol(seed), arm=arm, steps=PROBE_STEPS)
        if not path.exists():
            require(ds is not None, "missing calibration")
            rec = train.probe(factory(arm, seed), ds, val, first, WORKERS, MICRO, PROBE_STEPS)
            rec.update(key=tag)
            write_json(path, rec)
            train.release()
        rec = read(path)
        require(rec["key"] == tag and rec["headroom_ok"], "probe failed or wrong version")
        print("PROBE_OK", arm, rec["seconds_per_update"], rec["reserved_GiB"])


def fit(out, seed, arms, ds, val, blocks):
    root = out / f"seed{seed}-m8"
    root.mkdir(exist_ok=True)
    cfg = protocol(seed)
    immutable(root / "config.json", cfg)
    for epoch in range(1, 6):
        order = schedule(blocks, seed + epoch)
        require(len(order) == 16 * STEPS, "unexpected update count")
        for arm in arms:
            pause(out)
            train.epoch_run(root, arm, epoch, cfg, ds, val, order, factory=partial(factory, seed=seed))
            train.release()


def collect(seed, arms, out, gt, counts):
    root = out / f"seed{seed}-m8"
    cfg = protocol(seed)
    rows = {str(e): {k: verify_epoch(root, k, e, cfg) for k in arms} for e in range(1, 6)}
    scores, draws, curves, points, tiny = {}, {}, {}, {}, {}
    for k, row in rows["5"].items():
        folder = root / k / "e5"
        scores[k] = row["metrics"]["A"]
        draws[k], curves[k], points[k] = draws_for(root, 5, k, folder, row, gt, counts)
        f = root / f"tiny_{k}.json"
        if not f.exists():
            result = tiny_ap(gt, folder / "predictions_A.json", scores[k]["APeS"])
            write_json(f, dict(sha=row["prediction_sha256"]["A"], table=result))
        t = read(f)
        require(t["sha"] == row["prediction_sha256"]["A"], "stale per-class scores")
        tiny[k] = t["table"]
    pairs = [contrast(a, b, draws, scores) for a, b in CONFIRM if a in draws and b in draws]
    return dict(epochs=rows, curves=curves, points=points, tiny_by_class=tiny, pairs=pairs), draws, scores


def details(source, out, ref, gt):
    # Fold-by-class support for interpreting an apparent APeS improvement.
    result = {}
    for k in ("LocalGate", "Half"):
        row = ref["epochs"]["5"][k]
        pred = source / k / "e5" / "predictions_A.json"
        p = out / f"source_tiny_{k}.json"
        if not p.exists() and pred.exists():
            require(digest_file(pred) == row["prediction_sha256"]["A"], "source predictions changed")
            write_json(p, tiny_ap(gt, pred, row["metrics"]["A"]["APeS"]))
        result[k] = read(p) if p.exists() else None
    return result


def validate_dirs(a):
    source, out = a.source.resolve(), a.out.resolve()
    require(out != HERE.parent and source.is_dir(), "dedicated output and original seed42-m8 required")
    for src in (source, a.pilot):
        if src:
            src = src.resolve()
            require(
                src.is_dir() and not (src.is_relative_to(out) or out.is_relative_to(src)),
                "keep original inputs separate",
            )
    return source, out


def run(a):
    source, out = validate_dirs(a)
    ref = archive(source)
    code = protocol(42)
    immutable(out / "protocol.json", dict(source=SOURCE, base=code))
    gt = ground_truth()
    counts = weights(len(gt["images"]))
    supplement, historical_draws, historical_metrics = recover(source, a.pilot, out, ref, gt, counts)
    if a.command == "pair":
        print("PAIR_ONLY_DONE", out / "seed42_pairs.json")
        return
    pause(out)
    arms = ("CenterGate",) if a.command == "center" else ARMS
    seeds = (*SEEDS, 42) if a.command == "center" else SEEDS
    if a.command == "center":
        require(
            (out / "deliveries" / FINAL / "ready.json").is_file(),
            "complete all before the optional center stage",
        )
    n = 0 if a.command == "frozen" else sum(pending(out, seed, k) for seed in seeds for k in arms)
    missing = any(not (out / "replay" / k / "done.json").is_file() for k in MODES)
    require(shutil.disk_usage(out).free > (2 + 0.5 * n) * 2**30, "insufficient output space")
    ds = val = blocks = None
    if n or missing:
        train.check_environment(code)
        sizes, tr, va = train.data()
        ds, val = [Views(train.IMAGES, train.LABELS, sizes, names) for names in (tr, va)]
        require(len(ds) == 72760 and len(val) == 11136, "input count mismatch")
        if n:
            blocks = ds.blocks()
    info = dict(
        source=SOURCE,
        config=code,
        supplement=supplement,
        original={**ref["historical"], **{k: r["metrics"] for k, r in ref["epochs"]["5"].items()}},
        original_curves=ref["stats"]["5"]["curves"],
        original_tiny=details(source, out, ref, gt),
        runs={},
        probes={},
    )
    info["replay"] = replay(source, out / "replay", ref, code, val, gt, counts, lambda: pause(out))
    if n or missing:
        train.release()
    failures = []

    def deliver(name):
        pause(out)
        require(protocol(42) == code, "source changed during experiment")
        output(out, name, info)
        if a.push and not send(out, name):
            failures.append(name)

    if a.command != "center":
        deliver(FROZEN)
    if a.command != "frozen":
        if n:
            probes(out, arms, seeds[0], ds, val, blocks)
        allarms = (*ARMS, "CenterGate") if a.command == "center" else ARMS
        info["probes"] = {k: read(out / f"probe_{k}.json") for k in allarms}
        values = {"42": historical_metrics}
        for seed in seeds:
            if n:
                fit(out, seed, arms, ds, val, blocks)
            pause(out)
            group, draws, scores = collect(seed, allarms if seed != 42 else arms, out, gt, counts)
            info["runs"][str(seed)] = group
            if seed == 42:
                draws.update(historical_draws)
                scores.update(historical_metrics)
            values[str(seed)] = scores
            if a.command == "center":
                info.setdefault("center", {})[str(seed)] = [
                    contrast("CenterGate", b, draws, scores) for b in ("LocalGate", "Half", "BUTR")
                ]
            elif seed == 41:
                deliver(FIRST)
        info["means"] = paired_summary(values)
        deliver(CENTER if a.command == "center" else FINAL)
    if failures:
        print("RESULTS_LOCAL_SYNC_PENDING", failures)
        sys.exit(3)
    print("REPLICATION_DONE", a.command, "verified remote" if a.push else "local only")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("pair", "frozen", "all", "center", "sync", "status"))
    p.add_argument("--source", type=Path, help="original choice30 seed42-m8")
    p.add_argument("--out", type=Path, required=True, help="new dedicated experiment root")
    p.add_argument("--pilot", type=Path, help="optional old pilot seed42-m8 for missing draw caches")
    p.add_argument("--push", action="store_true")
    a = p.parse_args()
    if a.command == "status":
        status(a.out)
        return
    if a.command == "sync":
        require(a.push, "use sync --push")
        with lock(a.out):
            available = [k for k in NAMES if (a.out / "deliveries" / k / "ready.json").exists()]
            require(bool(available), "no completed bundles")
            succeeded = [send(a.out, k) for k in available]
            if not all(succeeded):
                sys.exit(3)
            print("SYNC_DONE", available)
        return
    require(
        a.source is not None and not (a.command == "pair" and a.push),
        "--source required, pair is local only",
    )
    validate_dirs(a)
    try:
        with lock(a.out):
            run(a)
    except train.Paused:
        print("PAUSED resume with the same arguments when STOP is removed")
        sys.exit(75)


if __name__ == "__main__":
    main()
