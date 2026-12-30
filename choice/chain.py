"""Single locked chain. No training entry point can bypass the frozen comparison."""

import argparse
import contextlib
import os
from pathlib import Path
import subprocess
import sys

# Import paired COCO before model registration installs faster_coco_eval.
from .prior import compare
from .protocol import ARMS, HERE, TARGET, config, immutable, require, write_json
from .publish import publish
from .report import collect, export
from .train import train_all, Paused, stop


def paths(out, diagnostics, old):
    out = out.resolve()
    require(out.is_absolute() and out != HERE.parent, "use a dedicated output directory")
    for src in (diagnostics, old):
        if src is not None:
            src = src.resolve()
            require(
                src.is_dir() and not out.is_relative_to(src) and not src.is_relative_to(out),
                "missing source directory or source/output overlap",
            )
    return out / "seed42-m8"


@contextlib.contextmanager
def lock(out):
    import fcntl

    out.mkdir(exist_ok=True, parents=True)
    with (out / "choice.lock").open("a+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def action(a):
    root = paths(a.out, a.diag, a.pilot)
    cfg = config()
    with lock(root.parent):
        root.mkdir(exist_ok=True)
        immutable(root / "config.json", cfg)
        file = root / "paired_e5_size_fixed12.json"
        require(a.diag is not None, "supply --diag with original cache")
        result = compare(a.diag)
        immutable(file, result)
        print("PRIOR_VERIFIED", result)
        if a.action == "pair":
            return
        if stop(root):
            raise Paused
        full = all(
            (root / arm / f"e{e}" / "done.json").is_file() for arm in ARMS for e in range(1, TARGET + 1)
        )
        if a.action in ("all", "probe") and (not full or a.action == "probe"):
            subprocess.run(
                [sys.executable, "-B", "-u", "-m", "unittest", "-v", "choice.tests"],
                cwd=HERE.parent,
                check=True,
            )
            train_all(root, cfg, probe_only=a.action == "probe")
        if a.action == "probe":
            return
        if stop(root):
            raise Paused
        require(config() == cfg, "training code changed during the run")
        summary = collect(root, cfg, a.pilot)
        export(root, summary)
        if a.push:
            if stop(root):
                raise Paused
            try:
                remote = publish(root)
            except Exception:
                print("SYNC_PENDING", root / "choice30-seed42-m8.zip", flush=True)
                raise
            write_json(root / "sync.json", dict(sha=remote))
        print("CHOICE30_E5_DONE", "verified remote" if a.push else "local only")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["pair", "probe", "all", "report"])
    p.add_argument("--diag", type=Path, help="old diagnostics-e5 folder (read only)")
    p.add_argument("--pilot", type=Path, help="old pilot seed42-m8 folder (read only)")
    p.add_argument(
        "--out",
        type=Path,
        default=Path(os.environ.get("CHOICE_OUT", HERE.parent / ".soda-screen30" / "choice30")),
    )
    p.add_argument("--push", action="store_true")
    a = p.parse_args()
    require(not a.push or a.action in ("all", "report"), "push after final report only")
    try:
        action(a)
    except Paused:
        print("CHOICE_PAUSED; remove your STOP file then repeat the same command")
        sys.exit(75)


if __name__ == "__main__":
    main()
