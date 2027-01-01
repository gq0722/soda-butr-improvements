"""One locally locked, restartable, wall-clock-limited structural study."""

import argparse
from datetime import datetime
from pathlib import Path
import os
import subprocess
import time
import shutil

# COCO import must precede model registration on the original server.
from .stats import collect
from .delivery import code_head, package, send, sync, verify, folder, forecast
from .validation import validate
from .data import StudyViews, coverage
from .plan import (
    ROOT,
    STAGES,
    REPLAY,
    PRIMARY,
    SEEDS,
    PREFIX,
    Clock,
    Pause,
    Limit,
    jobs,
    caps,
    protocol,
    read,
)
from .train import setup, probes, epoch_run, ablation, root_for
from choice.chain import lock
from choice.train import release
from choice.protocol import immutable
from soda_formal.data import require
from soda_formal.train import IMAGES, LABELS, PRE, write_json
from aligned30.protocol import data


def absolute_time(text):
    t = datetime.fromisoformat(text)
    require(t.tzinfo is not None, "--until needs an explicit offset such as +08:00")
    return t.timestamp()


def clean():
    files = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=normal",
            "--",
            "structure30",
            "choice",
            "replication",
            "pilot",
            "aligned30",
            "soda_formal",
            "src",
            "diagnose",
            "labels.zip",
            "cross_tile_geometry.py",
        ],
        cwd=ROOT,
    )
    require(not files.strip(), "use a clean detached worktree")


def layout():
    sizes, tr, va = data()
    for name, keys in (("train", tr), ("dev", va)):
        ds = StudyViews(IMAGES, LABELS, sizes, keys)
        require(
            ds.order_sha == protocol(44)[name + "_layout"], "unexpected tile layout"
        )
        print(name, ds.order_sha, coverage(ds))
    for s in STAGES:
        print(s, len(jobs(s)), sum(caps(s).values()))


def state(out, status, **details):
    write_json(
        out / "state.json",
        dict(status=status, time=time.time(), pid=os.getpid(), **details),
    )
    print("STATUS", status, details)


def status(out):
    for name in ("state.json", "clock.json", "budget.json"):
        if (out / name).exists():
            print(name, read(out / name))
    if (out / "STOP").exists():
        print("STOP requested")
    for stage in STAGES:
        root = folder(out, stage)
        if (root / "ready.json").is_file():
            sha = (
                read(root / "sync.json")["sha"]
                if (root / "sync.json").is_file()
                else "SYNC_PENDING"
            )
            print(PREFIX + stage, sha)
    for s in SEEDS:
        for arm in sorted(root_for(out, s).glob("*")):
            if not arm.is_dir():
                continue
            paths = list(arm.glob("e*/progress.json"))
            if paths:
                last = max((read(p) for p in paths), key=lambda x: x["step"])
                print(
                    "LAST_SAVED", s, arm.name, "e", last["epoch"], "step", last["step"]
                )
    print(
        "Probe-based forecast",
        read(out / "forecast.json") if (out / "forecast.json").is_file() else "pending",
    )


def budget(out, hours, until):
    require(0 < hours <= 96, "hours must be positive, at most 96")
    clock = Clock(out, hours, until)
    write_json(
        out / "budget.json",
        dict(
            hours=hours,
            start=clock.start,
            end=clock.end,
            hours_remaining=clock.remaining() / 3600,
        ),
    )
    return clock


def precheck(out):
    require(
        out.is_absolute()
        and not out.is_relative_to(ROOT)
        and not ROOT.is_relative_to(out),
        "use a separate absolute output directory outside the code worktree",
    )
    for src in (PRE, IMAGES, LABELS):
        require(not src.is_relative_to(out), "do not put the study above an input path")
    if not (out / "identity.json").exists():
        allowed = {
            "launcher.lock",
            "launch-status.txt",
            "launch.log",
            "choice.lock",
            "STOP",
            "pid.txt",
        }
        require(
            not out.exists() or all(p.name in allowed for p in out.iterdir()),
            "choose an empty, dedicated output",
        )
    clean()


def deliver(out, stage, ds, clock, source, probe_data):
    val = validate(out, stage, clock)
    if caps(stage):
        records, paired, means = collect(out, caps(stage), ds, clock)
    else:
        records, paired, means = [], {}, {}
    require(
        code_head() == source and protocol(44) == read(out / "identity.json")["config"],
        "code changed",
    )
    clean()
    summary = dict(
        stage=stage,
        source_sha=source,
        config=protocol(44),
        seeds=list(SEEDS),
        primary="ABC minus R at e5, original-image NMS AP. APeS secondary. Converted labels.",
        coverage=read(out / "coverage.json"),
        probes=probe_data,
        forecast_hours=forecast(probe_data),
        epochs_completed=sum(caps(stage).values()),
        records=records,
        elapsed_hours=(time.time() - clock.start) / 3600,
        validation_summary=val["means"] if val else None,
    )
    package(out, stage, summary, dict(fastdev=paired, means=means, validation=val))


def chain(out, clock, until_stage, push, source):
    ready = []
    for stage in STAGES:
        if (folder(out, stage) / "ready.json").is_file():
            require(len(ready) == list(STAGES).index(stage), "non-consecutive delivery")
            verify(out, stage)
            ready.append(stage)
    for stage in ready:
        if push and not (folder(out, stage) / "sync.json").exists():
            clock.guard(90)
            send(out, stage)
    if until_stage in ready:
        return
    clock.guard(300)
    require(
        shutil.disk_usage(out).free > (8 if ready else 70) * 2**30,
        "low free space (new run needs 70 GiB)",
    )
    state(out, "PREFLIGHT")
    train, dev = setup(out)
    probes(out, train, dev, clock)
    probe_data = {a: read(out / f"probe-{a}.json") for a in PRIMARY}
    plan = forecast(probe_data)
    write_json(out / "forecast.json", plan)
    print("FORECAST_HOURS", plan)
    for stage in STAGES:
        if stage in ready:
            continue
        for seed, arm, epoch in jobs(stage):
            clock.guard(300)
            state(out, "TRAIN_OR_RESUME", stage=stage, seed=seed, arm=arm, epoch=epoch)
            epoch_run(out, seed, arm, epoch, train, dev, clock)
            release()
            if epoch == 5:
                for mode in REPLAY.get(arm, ()):
                    state(
                        out, "INTERVENTION", stage=stage, seed=seed, arm=arm, mode=mode
                    )
                    ablation(out, seed, arm, mode, dev, clock)
                    release()
        state(out, "EVALUATE_AND_PACKAGE", stage=stage)
        deliver(out, stage, dev, clock, source, probe_data)
        if push:
            send(out, stage)
        if stage == until_stage:
            break


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("layout", "status", "probe", "run", "sync"))
    p.add_argument("--out", type=Path)
    p.add_argument("--hours", type=float, default=72)
    p.add_argument("--until", type=absolute_time)
    p.add_argument("--through", choices=list(STAGES), default=next(reversed(STAGES)))
    p.add_argument("--push", action="store_true")
    a = p.parse_args(argv)
    if a.action == "layout":
        layout()
        return 0
    require(
        a.out is not None and a.out.is_absolute(), "supply --out /absolute/new/path"
    )
    out = a.out.resolve()
    if a.action == "status":
        status(out)
        return 0
    precheck(out)
    source = code_head()
    with lock(out):
        if a.action == "sync":
            require(
                a.push and (out / "identity.json").is_file(),
                "sync requires the matching OUT and --push",
            )
            require(read(out / "identity.json")["source_sha"] == source, "wrong source")
            return 0 if sync(out, refresh=True) else 3
        immutable(out / "identity.json", dict(source_sha=source, config=protocol(44)))
        clock = budget(out, a.hours, a.until)
        last = "00-probe" if a.action == "probe" else a.through
        try:
            chain(out, clock, last, a.push, source)
            unpushed = [
                s
                for s in STAGES
                if (folder(out, s) / "ready.json").is_file()
                and not (folder(out, s) / "sync.json").exists()
            ]
            if a.push and unpushed:
                state(out, "SYNC_PENDING", stages=unpushed)
                return 3
            state(out, "DONE_THROUGH", stage=last, push_requested=a.push)
            return 0
        except (Pause, Limit) as exc:
            reason = "STOPPED" if isinstance(exc, Pause) else "BUDGET_STOP"
            state(out, reason, reason=str(exc))
            return 75 if isinstance(exc, Pause) else 76
        except Exception as exc:
            state(out, "FAILED", kind=type(exc).__name__)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
