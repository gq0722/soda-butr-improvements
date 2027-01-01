"""Read only a completed, sealed structure30 stage. No GPU, training or recomputed thresholds."""

import hashlib
from zipfile import ZipFile

from aligned30.paired import ground_truth
from soda_formal.data import Tiles, require, manifests, digest
from structure30.plan import FILES, STAGES, caps, read, protocol, val_arms
from structure30.stats import strata, tiny_hits, matched
from structure30.data import order_rows
from structure30.validation import label_data, names_for
from .geometry import audit, LABELS

BASE = "6db7f470eddb0835ed2547e3f4456b6afa5440f0"
ELIGIBLE = tuple(STAGES)[3:]
SUPPORT = {"fastdev": (22, 192, 73, 223), "val5017": (210, 1972, 504, 2580)}
GROUPS = ("repair", "context", "other_peer", "no_peer")
EXTRA = ("context16", "context64")
ARMS = ("R", "ABC", "ABC_off", "ABC_self", "C", "C_off", "C_self", "AB")
CONTRASTS = (
    ("ABC", "R"),
    ("C", "R"),
    ("ABC", "AB"),
    ("ABC", "ABC_off"),
    ("C", "C_off"),
    ("ABC", "ABC_self"),
    ("C", "C_self"),
)


def safe_json(p):
    require(p.is_file() and not p.is_symlink(), "missing or linked stage input")
    return read(p)


def stage_info(root, stage=None):
    stamp = safe_json(root / "identity.json")
    require(
        stamp == {"source_sha": BASE, "config": protocol(44)},
        "training identity mismatch",
    )
    available = [
        s for s in ELIGIBLE if (root / "deliveries" / s / "ready.json").is_file()
    ]
    require(available, "no complete e5 stage (03-pair44 or newer)")
    stage = stage or available[-1]
    require(stage in available, "stage is not sealed")
    folder = root / "deliveries" / stage
    marker = safe_json(folder / "ready.json")
    require(
        marker["stage"] == stage and marker["source_sha"] == BASE,
        "different stage or source",
    )
    files = {f: digest(folder / "export" / f) for f in FILES}
    require(marker["files"] == files, "sealed report changed")
    archive = folder / f"struct30-{stage}.zip"
    require(digest(archive) == marker["zip"], "stage archive mismatch")
    with ZipFile(archive) as z:
        require(tuple(z.namelist()) == FILES, "wrong report archive contents")
        for f in FILES:
            require(
                hashlib.sha256(z.read(f)).hexdigest() == files[f],
                "inconsistent archive",
            )
    summary = safe_json(folder / "export" / "summary.json")
    stats = safe_json(folder / "export" / "paired.json")
    require(
        summary["stage"] == stage
        and summary["source_sha"] == BASE
        and summary["config"] == stamp["config"]
        and summary["epochs_completed"] == sum(caps(stage).values()),
        "unexpected training summary",
    )
    require(
        bool(stats["validation"]) == bool(val_arms(stage)),
        "unexpected validation status",
    )
    return stage, files, summary, stats


def geometry(root, split):
    dims, ids = manifests(LABELS)
    if split == "val5017":
        names = names_for()
        sizes = safe_json(root / "val5017" / "sizes.json")
        gt = label_data(names, sizes)
        part = "val"
    else:
        require(split == "fastdev", "unknown split")
        names = ids["fastdev"]
        sizes = dims
        gt = ground_truth()
        part = "train"
    index = {}
    info = audit(names, sizes, part, index)
    checks = {
        a["id"]: (a["image_id"], a["category_id"] - 1)
        for a in gt["annotations"]
        if a["area"] <= 144
    }
    require(
        checks == {k: (int(names[x[0]]), x[2]) for k, x in index.items()},
        "annotation order mismatch",
    )
    groups = {g: {k for k, x in index.items() if x[1] == g} for g in GROUPS}
    for j, g in enumerate(EXTRA, 3):
        groups[g] = {k for k, x in index.items() if x[1] != "repair" and x[j]}
    require(
        tuple(len(groups[g]) for g in GROUPS) == SUPPORT[split], "wrong stratification"
    )
    bins = strata(gt, order_rows(Tiles(None, None, sizes, names).rows, sizes))
    require(
        bins["other"] == groups["no_peer"]
        and bins["visible"] == set(index) - groups["no_peer"],
        "peer disagreement",
    )
    return gt, index, groups, bins, info


def verify_hits(hits, point, bins, row):
    if hits is None:
        require(point is None, "lost operating point")
    else:
        require(point is not None and hits <= set.union(*bins.values()), "unknown hit")
        n = sum(len(g) for g in bins.values())
        require(abs(100 * len(hits) / n - point["tiny_recall"]) < 1e-7, "wrong recall")
    expected = {
        k: dict(n=len(ids), hit=None if hits is None else len(hits & ids))
        for k, ids in bins.items()
    }
    require(expected == row["recall20"], "unmatched per-cohort totals")


def collect_hits(root, stage, split, seed, gt, bins, summary, detail):
    if split == "fastdev":
        direct = {
            arm for (s, arm), limit in caps(stage).items() if s == seed and limit >= 5
        }
        wanted = [a for a in ARMS if a.split("_")[0] in direct]
        require(
            set(wanted) == set(detail["arms"]).intersection(ARMS),
            "incomplete case list",
        )
        rows = {
            r["arm"]: r
            for r in summary["records"]
            if r["epoch"] == 5 and r["seed"] == seed
        }
    else:
        wanted = [a for a in ARMS if a in val_arms(stage)]
        require(
            set(detail["arms"]) == set(val_arms(stage)), "unexpected validation rows"
        )
        rows = detail["arms"]
    hits = {}
    for arm in wanted:
        info = detail["arms"][arm]
        point = info["curves"]["20"]
        if split == "fastdev":
            dest = root / f"seed{seed}-m8" / arm / "e5"
            pred = dest / "predictions_A.json"
            sha = rows[arm]["prediction_sha256"]["A"]
            require(digest(pred) == sha, "prediction hash mismatch")
            ref = safe_json(dest / "audit.json")
            require(
                ref["key"] == dict(sha=sha, point=point, version=1),
                "wrong operating point",
            )
            hit = tiny_hits(gt, safe_json(pred), point)
            require(
                (None if hit is None else sorted(hit)) == ref["hits"],
                "development hits changed",
            )
        else:
            dest = root / "val5017" / f"{seed}-{arm}"
            path = dest / "local.json"
            require(
                safe_json(dest / "done.json") == info
                and digest(path) == info["local_sha256"],
                "validation cache mismatch",
            )
            require(
                info["key"]["seed"] == seed
                and info["key"]["arm"] == arm
                and info["key"]["epoch"] == 5,
                "wrong validation snapshot",
            )
            hh = safe_json(path)["hits"]
            hit = None if hh is None else set(hh)
            require(hh is None or sorted(hit) == hh, "duplicate validation hits")
        verify_hits(hit, point, bins, info)
        hits[arm] = hit
    published = {(p["left"], p["right"]): p for p in detail["pairs"]}
    for a, b in CONTRASTS:
        if a in hits and b in hits:
            require(
                matched(hits[a], hits[b], bins) == published[a, b]["matched20"],
                "official pair disagrees",
            )
    return hits
