"""A is always the primary evaluation rule. The model named A is a different axis."""

import numpy as np

from aligned30.paired import COCO, COCOeval, ground_truth
from choice.protocol import verify_epoch
from choice.prior import weights, contrast
from choice.report import draws_for
from replication.replay import tiny_ap
from soda_formal.data import require, digest
from soda_formal.train import write_json
from .data import MICRO
from .plan import protocol, read, SEEDS, REPLAY
from .train import root_for


def strata(gt, rows):
    """Label each tiny original instance ONCE, independently of detections.
    Visibility is opportunity, not evidence that a learned query used a peer.
    """
    by_image = {}
    for i, (name, x, y) in enumerate(rows):
        by_image.setdefault(int(name), []).append((i // MICRO, x, y))
    dims = {im["id"]: (im["width"], im["height"]) for im in gt["images"]}
    result = {"visible": set(), "other": set()}
    for r in gt["annotations"]:
        if r["area"] > 144 or r.get("iscrowd", 0):
            continue
        src = r["image_id"]
        width, height = dims[src]
        x, y, w, h = r["bbox"]
        ok = False
        for g, u, v in by_image[src]:
            x1, y1 = max(u, x), max(v, y)
            x2, y2 = min(u + 800, width, x + w), min(v + 800, height, y + h)
            if x1 >= x2 or y1 >= y2:
                continue
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if any(
                g == g2
                and (u, v) != (a, b)
                and a <= cx < min(a + 800, width)
                and b <= cy < min(b + 800, height)
                for g2, a, b in by_image[src]
            ):
                ok = True
                break
        result["visible" if ok else "other"].add(r["id"])
    require(result["visible"].isdisjoint(result["other"]), "ambiguous GT groups")
    return result


def tiny_hits(gt, det, point):
    # Match against ALL same-category GT before separating the two strata.
    # Use the exact threshold chosen on all object sizes and do not split ties.
    if point is None:
        return None
    if point["threshold"] is None or not det:
        require(point["tiny_recall"] == 0, "inconsistent empty operating point")
        return set()
    ref = COCO()
    ref.dataset = gt
    ref.createIndex()
    ev = COCOeval(ref, ref.loadRes(det), "bbox")
    ev.params.iouThrs = np.array([0.5])
    ev.params.areaRng = [[0, 144]]
    ev.params.areaRngLbl = ["extremely_small"]
    ev.params.maxDets = [100]
    ev.evaluate()
    hits = set()
    total = 0
    for row in ev.evalImgs:
        if row is None:
            continue
        total += int(np.sum(row["gtIgnore"] == 0))
        good = (np.asarray(row["dtScores"]) >= point["threshold"]) & ~row["dtIgnore"][
            0
        ].astype(bool)
        hits.update(int(v) for v in row["dtMatches"][0, good] if v > 0)
    require(
        total and abs(len(hits) * 100 / total - point["tiny_recall"]) < 1e-7,
        "stratified recall replay",
    )
    return hits


def matched(left, right, bins):
    if left is None or right is None:
        return None
    result = {}
    for name, ids in bins.items():
        a, b = left & ids, right & ids
        result[name] = dict(
            n=len(ids),
            both=len(a & b),
            left_only=len(a - b),
            right_only=len(b - a),
            neither=len(ids - (a | b)),
            delta_recall_pp=(len(a) - len(b)) * 100 / len(ids) if ids else None,
        )
    return result


def audit(dest, entry, gt, point, bins):
    path = dest / "audit.json"
    pred = dest / "predictions_A.json"
    key = dict(sha=entry["prediction_sha256"]["A"], point=point, version=1)
    if not path.is_file():
        hits = tiny_hits(gt, read(pred), point)
        classes = tiny_ap(gt, pred, entry["metrics"]["A"]["APeS"])
        write_json(
            path,
            dict(
                key=key,
                hits=sorted(hits) if hits is not None else None,
                tiny_classes=classes,
            ),
        )
    record = read(path)
    require(record["key"] == key, "prediction/operating point changed")
    hits = set(record["hits"]) if record["hits"] is not None else None
    if hits is not None:
        require(hits <= set.union(*bins.values()), "unknown hit")
        require(
            abs(len(hits) * 100 / sum(map(len, bins.values())) - point["tiny_recall"])
            < 1e-7,
            "changed hit list",
        )
    return hits, record["tiny_classes"]


DESIGN = (
    ("ABC", "R"),
    ("A", "R"),
    ("B", "R"),
    ("C", "R"),
    ("Aux", "R"),
    ("A", "Aux"),
    ("ABC", "ABC_off"),
    ("C", "C_off"),
    ("ABC", "ABC_self"),
    ("C", "C_self"),
    ("A", "A_flat"),
    ("A", "A_uniform"),
    ("B", "B_noside"),
    ("ABC_off", "R"),
    ("C_off", "R"),
    ("AB", "R"),
    ("AC", "R"),
    ("BC", "R"),
    ("ABC", "BC"),
    ("ABC", "AC"),
    ("ABC", "AB"),
    ("AB", "A"),
    ("AB", "B"),
    ("AC", "A"),
    ("AC", "C"),
    ("BC", "B"),
    ("BC", "C"),
)


def factorial(samples, scores):
    """Balanced main effects and difference-in-differences, not best-arm ranking."""
    keys = ("R", "A", "B", "C", "AB", "AC", "BC", "ABC")
    if not all(k in scores for k in keys):
        return {}
    result = {}
    for effect in keys[1:]:
        coef = {
            k: (-1) ** sum(c not in k for c in effect) / (2 ** (3 - len(effect)))
            for k in keys
        }
        report = {}
        for j, name in enumerate(("AP", "APeS")):
            delta = sum(v * scores[k][name] for k, v in coef.items())
            draws = sum(v * samples[k][j] for k, v in coef.items())
            draws = draws[np.isfinite(draws)]
            report[name] = dict(
                delta=delta,
                ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
                valid=len(draws),
            )
        result[effect] = report
    return result


def replay_record(root, arm, mode, entry):
    dest = root / (arm + "_" + mode) / "e5"
    rec = read(dest / "done.json")
    require(
        rec["config"] == dict(entry["config"], intervention=mode)
        and rec["epoch"] == 5
        and rec["step"] == entry["step"]
        and rec["images"] == 512
        and rec["tiles"] == 11136
        and rec["snapshot_sha256"] == entry["snapshot_sha256"],
        "replay provenance",
    )
    for g in ("A", "S"):
        require(
            digest(dest / f"predictions_{g}.json") == rec["prediction_sha256"][g],
            "replay file changed",
        )
    return rec


def assess(root, entries, epoch, gt, bins, counts, clock):
    samples, scores, hits, info = {}, {}, {}, {}
    for arm, rec in entries.items():
        folder = root / arm / f"e{epoch}"
        if not (root / f"draws_e{epoch}_{arm}.json").exists():
            clock.guard(150)
        sample, curve, fixed = draws_for(root, epoch, arm, folder, rec, gt, counts)
        scores[arm] = rec["metrics"]["A"]
        samples[arm] = sample
        item = dict(curves=curve, fixed025=fixed)
        if epoch >= 5:
            hits[arm], item["tiny_classes"] = audit(folder, rec, gt, curve["20"], bins)
            item["recall20"] = {
                k: dict(
                    n=len(ids),
                    hit=len(ids & hits[arm]) if hits[arm] is not None else None,
                )
                for k, ids in bins.items()
            }
        info[arm] = item
    pairs = []
    for a, b in DESIGN:
        if a not in samples or b not in samples:
            continue
        p = contrast(a, b, samples, scores)
        if epoch >= 5:
            p["matched20"] = matched(hits[a], hits[b], bins)
        pairs.append(p)
    return dict(arms=info, pairs=pairs, factorial=factorial(samples, scores))


def averages(paired):
    """Descriptive across-seed means. Never treat images as training replicates."""
    result = {}
    for ep in ("5", "10"):
        parts = [paired.get(str(s), {}).get(ep, {}).get("pairs", []) for s in SEEDS]
        sets = [{(d["left"], d["right"]): d for d in ds} for ds in parts]
        combined = []
        for k in DESIGN:
            if not all(k in group for group in sets):
                continue
            row = dict(left=k[0], right=k[1])
            for metric in ("AP", "APeS"):
                values = [ds[k][metric]["delta"] for ds in sets]
                row[metric] = dict(
                    deltas=values,
                    mean=float(np.mean(values)),
                    both_positive=min(values) > 0,
                )
            combined.append(row)
        if combined:
            result[ep] = combined
    return result


def collect(out, limits, dev, clock):
    gt = ground_truth()
    bins = strata(gt, dev.rows)
    require(
        [len(bins[k]) for k in ("visible", "other")] == [287, 223],
        "tiny strata changed",
    )
    counts = weights(len(gt["images"]))
    records = []
    paired = {}
    for seed in SEEDS:
        root = root_for(out, seed)
        cfg = protocol(seed)
        selected = {}
        for (s, arm), limit in limits.items():
            if s != seed:
                continue
            for epoch in range(1, limit + 1):
                clock.guard(10)
                item = verify_epoch(root, arm, epoch, cfg)
                entries = {arm: item}
                if epoch == 5:
                    for mode in REPLAY.get(arm, ()):
                        entries[arm + "_" + mode] = replay_record(root, arm, mode, item)
                for a, r in entries.items():
                    records.append(
                        dict(
                            seed=seed,
                            arm=a,
                            **{k: v for k, v in r.items() if k != "config"},
                        )
                    )
                if epoch in (5, 10) or (
                    seed == 44 and epoch in (1, 3) and arm in ("R", "ABC")
                ):
                    selected.setdefault(epoch, {}).update(entries)
        if selected:
            paired[str(seed)] = {
                str(e): assess(root, rows, e, gt, bins, counts, clock)
                for e, rows in selected.items()
            }
    return records, paired, averages(paired)
