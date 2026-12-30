"""Frozen protocol, configuration and integrity checks."""

from pathlib import Path
import hashlib

from aligned30.protocol import STEPS, read
from soda_formal.data import require, digest
from soda_formal.train import write_json
from pilot.run import version
from .model import MODES

HERE = Path(__file__).resolve().parent
BASE = read(HERE.parent / "diagnose" / "reference.json")
ARMS = tuple(MODES)
WORKERS = 4
PROBE_STEPS = 50
SEED, MICRO = 42, 8
TARGET = 5
MILESTONES = (3, 5)
DRAWS = 1000
RESULT_FILES = ("REPORT.md", "summary.json", "classes.csv", "paired_e5_size_fixed12.json")


def config():
    parent = version()
    require(parent == BASE["config"]["code"], "pilot sources differ from 1eb7253")
    files = [
        HERE / p
        for p in (
            "model.py",
            "protocol.py",
            "train.py",
            "chain.py",
            "prior.py",
            "prior.json",
            "report.py",
        )
    ]
    files += [HERE.parent / p for p in ("diagnose/stats.py", "aligned30/paired.py")]
    src = b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in files)
    key = dict(BASE["config"])
    del key["arm"]
    key.update(
        protocol="choice30-v1 / pilot30-v1 / fastdev512 converted / no EMA",
        parent=parent,
        workers=WORKERS,
        code=hashlib.sha256(parent.encode() + src).hexdigest(),
    )
    return key


def immutable(path, value):
    if path.exists():
        require(read(path) == value, "refuse incompatible file: " + str(path))
    else:
        write_json(path, value)


def verify_epoch(root, arm, epoch, cfg):
    folder = root / arm
    dest = folder / f"e{epoch}"
    report = read(dest / "done.json")
    require(
        report["config"] == dict(cfg, arm=arm)
        and report["epoch"] == epoch
        and report["step"] == epoch * STEPS
        and report["images"] == 512
        and report["tiles"] == 11136
        and set(report["metrics"]) == {"A", "S"},
        "wrong record",
    )
    require(digest(folder / f"epoch-{epoch:02d}.pt") == report["snapshot_sha256"], "checkpoint changed")
    for rule in ("A", "S"):
        require(
            digest(dest / f"predictions_{rule}.json") == report["prediction_sha256"][rule],
            "missing or altered predictions",
        )
    return report
