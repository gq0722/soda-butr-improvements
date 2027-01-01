"""Frozen study design, reporting boundaries and explicit time budget."""

import hashlib
import json
import time
from pathlib import Path
from collections import OrderedDict

from choice.protocol import config as parent_config
from soda_formal.data import require
from soda_formal.train import write_json

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "structure30"
STEPS = 4548
SEEDS = (44, 45)
PRIMARY = ("R", "ABC")
SINGLE = ("A", "B", "C")
PAIR = ("AB", "AC", "BC")
ALL = ("R", "A", "B", "C", "AB", "AC", "BC", "ABC", "Aux")
REPLAY = {
    "ABC": ("off", "self"),
    "C": ("off", "self"),
    "A": ("flat", "uniform"),
    "B": ("noside",),
}
BUDGET_NOTE = (
    "First start is fixed across resumes. Hours can be increased explicitly up to 96."
)
# No result-dependent selection. Intermediate reports are strictly descriptive.
STAGES = OrderedDict(
    [
        ("00-probe", []),
        ("01-first", [(44, PRIMARY, 1)]),
        ("02-trend", [(44, PRIMARY, 3)]),
        ("03-pair44", [(44, PRIMARY, 5)]),
        ("04-pair45", [(45, PRIMARY, 5)]),
        ("04b-valpair", []),
        ("05-single44", [(44, SINGLE, 5)]),
        ("06-single45", [(45, SINGLE, 5)]),
        ("07-aux", [(s, ("Aux",), 5) for s in SEEDS]),
        ("08-val5017", []),
        ("09-double44", [(44, PAIR, 5)]),
        ("10-double45", [(45, PAIR, 5)]),
        ("11-long44", [(44, PRIMARY, 10)]),
        ("12-long45", [(45, PRIMARY, 10)]),
    ]
)
EXTRA = {
    "04b-valpair": ("R", "ABC"),
    "08-val5017": ("A", "B", "C", "Aux", "ABC_off", "C_off"),
}


def val_arms(stage):
    arms = []
    for s in STAGES:
        arms.extend(EXTRA.get(s, ()))
        if s == stage:
            break
    return tuple(arms)


FILES = ("REPORT.md", "summary.json", "metrics.csv", "paired.json")
PREFIX = "results/struct30-"


def caps(stage):
    require(stage in STAGES, "unknown stage")
    slots = {}
    for k, runs in STAGES.items():
        for seed, arms, ep in runs:
            for a in arms:
                slots[seed, a] = ep
        if k == stage:
            break
    return slots


def jobs(stage):
    prev = {}
    for k, runs in STAGES.items():
        result = []
        for seed, arms, limit in runs:
            for ep in range(1, limit + 1):
                for arm in arms:
                    if ep > prev.get((seed, arm), 0):
                        result.append((seed, arm, ep))
                        prev[seed, arm] = ep
        if k == stage:
            return result
    raise ValueError("unknown stage")


def fingerprint():
    files = sorted(HERE.glob("*.py")) + [
        ROOT / "choice" / "train.py",
        ROOT / "replication" / "replay.py",
        ROOT / "choice" / "publish.py",
    ]
    return hashlib.sha256(
        b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in files)
    ).hexdigest()


def protocol(seed):
    return dict(
        parent_config(),
        seed=seed,
        study=fingerprint(),
        protocol="struct30-v1 / eight spatial neighbors incl self / no EMA / converted labels",
        train_order="reverse 2x2 scan; shuffle fixed groups of 8; all tiles + 8 pad",
        train_layout="62ea01fd47fea235a7d60f4537bb02295a7cd17f64078eecd48c65f24ab08be3",
        dev_layout="3d54612c75dc454b63ad75c61f152e65eab57ec520724ffa4e1fe274da5650c8",
        tile=800,
        stride=650,
        lr=[2e-5, 2e-4],
        steps_per_epoch=STEPS,
        metrics="A primary, S separate / 1000 image pairs",
    )


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class Pause(Exception):
    pass


class Limit(Exception):
    pass


class Clock:
    """Keep a first-launch wall clock even after restart; never reset the budget."""

    def __init__(self, out, hours, until=None):
        self.out = out
        p = out / "clock.json"
        if not p.exists():
            write_json(p, dict(start=time.time()))
        self.start = read(p)["start"]
        self.end = self.start + hours * 3600
        if until is not None:
            self.end = min(self.end, until)

    def guard(self, seconds=0):
        if (self.out / "STOP").exists():
            raise Pause("STOP")
        if time.time() + seconds >= self.end:
            raise Limit("time reserve")

    def remaining(self):
        return max(0, self.end - time.time())
