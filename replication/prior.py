"""Read-only import of the archived seed, with paired draws checked against the signed-off table."""

import hashlib
import json
import numpy as np
from choice.prior import contrast
from choice.report import draws_for
from choice.protocol import BASE, DRAWS, STEPS, digest, read, require, write_json

SOURCE = "9231f380cd9aa7ba037f6444638cf12dbc46fb4a"
SUMMARY_SHA = "e630c131b8870391a45a542d9627c92911481ceb1e8ce5ffc358bffc1b163dfa"
ARMS = ("BUTR", "Half", "LocalGate")
SEEDS = (41, 43)
NEW_PAIRS = [(a, b) for a in ("Half", "LocalGate") for b in ("BUTR", "Guide", "Fixed", "Adapt")]
CONFIRM = [("LocalGate", "BUTR"), ("Half", "BUTR"), ("LocalGate", "Half")]


def archive(source):
    s = read(source / "export" / "summary.json")
    text = json.dumps(s, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(
        hashlib.sha256(text.encode()).hexdigest() == SUMMARY_SHA,
        "expected choice30 summary from " + SOURCE,
    )
    require(s["historical"] == BASE["metrics"] and not s["missing_old_pairs"], "wrong historical metrics")
    return s


def verify_pairs(pairs, samples, metrics):
    for ref in pairs:
        test = contrast(ref["left"], ref["right"], samples, metrics)
        for key in ("AP", "APeS"):
            for field in ("delta", "ci95", "valid"):
                require(
                    np.allclose(test[key][field], ref[key][field], atol=1e-9, rtol=0),
                    "reference interval mismatch",
                )


def recover(source, pilot, out, ref, gt, counts):
    rows = ref["epochs"]["5"]
    metrics = {k: v["metrics"]["A"] for k, v in rows.items()}
    metrics.update({k: v["A"] for k, v in ref["historical"].items()})
    samples = {}
    for arm, expected in metrics.items():
        current = arm in rows
        config = rows[arm]["config"] if current else dict(BASE["config"], arm=arm)
        cached = source / f"draws_e5_{arm}.json"
        if cached.is_file():
            c = read(cached)
            key = c["key"]
            require(
                key["metrics"] == expected
                and key["config"] == config
                and key["count"] == DRAWS
                and key["seed"] == 20261223
                and key["epoch"] == 5,
                "cache mismatch " + arm,
            )
            if current:
                require(key["sha"] == rows[arm]["prediction_sha256"]["A"], "wrong predictions " + arm)
            arr = np.asarray(c["draws"], dtype=float)
        else:
            require(current or pilot is not None, "missing old pair cache, supply --pilot /old/seed42-m8")
            folder = (source if current else pilot) / arm / "e5"
            row = read(folder / "done.json")
            require(
                row["config"] == config and row["metrics"]["A"] == expected and row["step"] == 5 * STEPS,
                "wrong original e5 record",
            )
            if current:
                require(
                    digest(folder / "predictions_A.json") == rows[arm]["prediction_sha256"]["A"],
                    "wrong predictions",
                )
            arr, _, _ = draws_for(out, 5, arm, folder, row, gt, counts)
        require(arr.shape == (2, DRAWS), "invalid draw file")
        samples[arm] = arr
    verify_pairs(ref["stats"]["5"]["pairs"], samples, metrics)
    report = dict(
        source=SOURCE,
        verified=len(ref["stats"]["5"]["pairs"]),
        exploratory=True,
        pairs=[contrast(a, b, samples, metrics) for a, b in NEW_PAIRS],
    )
    write_json(out / "seed42_pairs.json", report)
    print("ARCHIVE_VERIFIED", report, flush=True)
    return report, samples, metrics


def paired_summary(values):
    # Training seeds are the units of replication. No pooled image/seed CI.
    result = []
    for a, b in CONFIRM:
        row = dict(left=a, right=b)
        for key in ("AP", "APeS"):
            deltas = {
                str(seed): values[str(seed)][a][key] - values[str(seed)][b][key] for seed in (*SEEDS, 42)
            }
            new = [deltas[str(i)] for i in SEEDS]
            row[key] = dict(
                deltas=deltas,
                new_seeds_mean=float(np.mean(new)),
                new_seeds_range=[min(new), max(new)],
                all_seeds_descriptive_mean=float(np.mean(list(deltas.values()))),
            )
        result.append(row)
    return result
