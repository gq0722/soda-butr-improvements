"""Paired image bootstrap for frozen SODA-D predictions (CPU only)."""
import argparse
import contextlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

METRICS = ("AP", "AP50", "AP75", "APeS")



def image_matches(record, gt, categories, group):
    coco = COCO()
    coco.dataset = dict(images=[{"id": int(record["image"])}], annotations=gt,
                        categories=categories, info={})
    coco.createIndex()
    detections = record[group]
    if detections:
        predictions = coco.loadRes(detections)
    else:
        predictions = COCO()
        predictions.dataset = dict(coco.dataset, annotations=[])
        predictions.createIndex()
    ev = COCOeval(coco, predictions, "bbox")
    ev.params.areaRng = [[0, 1e10], [0, 144]]
    ev.params.areaRngLbl = ["all", "extremely_small"]
    ev.params.maxDets = [100]
    ev.evaluate()
    return ev.evalImgs


def read_matches(paths, images, labels, categories, groups):
    # Keep only the scores, match outcomes, and GT counts needed for resampling.
    blocks = {key: [[] for _ in range(2*len(categories))] for key in groups}
    for index, path in enumerate(paths):
        record = json.loads(path.read_text())
        name = path.stem
        if str(record["image"]) != name:
            raise ValueError(f"Prediction/image mismatch at {path}")
        with images.open(name+".jpg") as file, Image.open(file) as im:
            dimensions = np.array(im.size*2, dtype=np.float32)
        data = np.fromstring(labels.read(f"labels/val/{name}.txt").decode(), sep=" ").reshape(-1,5)
        xywh = data[:,1:].astype(np.float32)
        corners = np.concatenate((xywh[:,:2]-xywh[:,2:]/2, xywh[:,:2]+xywh[:,2:]/2), axis=1)*dimensions
        gt = []
        for j, ((l,t,r,b), cat) in enumerate(zip(corners.tolist(), data[:,0])):
            gt.append(dict(id=j+1, image_id=int(name), category_id=int(cat)+1,
                           bbox=[l,t,r-l,b-t], area=(r-l)*(b-t), iscrowd=0))
        with contextlib.redirect_stdout(io.StringIO()):
            for group in groups:
                entries = image_matches(record,gt,categories,group)
                for block, entry in zip(blocks[group],entries):
                    if entry is None:
                        block.append(None)
                        continue
                    # Encode outcomes across IoU thresholds in 20 bits per detection.
                    valid = ~entry["dtIgnore"]
                    tp = (entry["dtMatches"] > 0) & valid
                    bits = (1 << np.arange(10,dtype=np.uint32))
                    flags = (bits @ tp.astype(np.uint32)) | ((bits @ valid.astype(np.uint32)) << 10)
                    block.append((np.asarray(entry["dtScores"]),flags,np.count_nonzero(entry["gtIgnore"]==0)))
        if (index+1)%500==0:
            print("matched originals",index+1,flush=True)
    return blocks


def accumulate(block, counts):
    scores, flags = [], []
    positives = 0
    for entry,n in zip(block,counts):
        if entry is None or n==0:
            continue
        sc,fl,ng=entry
        positives += int(n)*ng
        # Duplicate whole images, preserving within-image ordering for tied scores.
        scores.extend([sc]*int(n))
        flags.extend([fl]*int(n))
    if not positives:
        return np.full(10,np.nan)
    score=np.concatenate(scores)
    outcome=np.concatenate(flags)[np.argsort(-score,kind="stable")]
    values=np.zeros(10)
    recall_grid=np.linspace(0,1,101)
    for i in range(10):
        tp=((outcome >> i)&1).cumsum()
        valid=((outcome >> (10+i))&1).cumsum()
        if not len(tp):
            continue
        precision=tp/(valid+np.spacing(1))
        envelope=np.maximum.accumulate(precision[::-1])[::-1]
        ids=np.searchsorted(tp/positives,recall_grid,side="left")
        values[i]=envelope[ids[ids<len(tp)]].sum()/101
    return values


def eval_metrics(blocks,counts):
    aps=np.array([accumulate(block,counts) for block in blocks]).reshape(-1,2,10)
    return 100*np.array([np.nanmean(aps[:,0]),np.nanmean(aps[:,0,0]),
                         np.nanmean(aps[:,0,5]),np.nanmean(aps[:,1])])


def summarize_geometry(paths):
    coverage = dict(es_gt=0, paired_es_gt=0, paired_clipped_es_gt=0)
    strata = {}
    edge_counts = np.zeros(4, dtype=int)
    edge_errors = {}
    detailed_images = 0
    for path in paths:
        data = json.loads(path.read_text())["diagnostics"]
        for key in coverage:
            coverage[key] += data.get(key, 0)
        for name, row in data["strata"].items():
            entry = strata.setdefault(name, {"pairs": 0, "groups": {}})
            entry["pairs"] += row["pairs"]
            for group, stats in row.items():
                if group == "pairs":
                    continue
                totals = entry["groups"].setdefault(group, np.zeros(5))
                totals += [stats["sum_iou"], *stats["sum_absolute_edge_error_px"]]
        if "clipped_edges" in data:
            detailed_images += 1
            stats = data["clipped_edges"]
            edge_counts += stats["counts"]
            for group, errors in stats["sum_error_px"].items():
                totals = edge_errors.setdefault(group, np.zeros(4))
                totals += errors

    for entry in strata.values():
        if entry["pairs"]:
            for group, totals in entry["groups"].items():
                averages = totals / entry["pairs"]
                entry["groups"][group] = dict(mean_iou=float(averages[0]),
                                              mean_absolute_edge_error_px=averages[1:].tolist())
        else:
            entry["groups"] = {}
    denominator = coverage["es_gt"]
    result = dict(images=len(paths), es_gt=denominator, paired_es_gt=coverage["paired_es_gt"],
                  paired_es_fraction=coverage["paired_es_gt"]/denominator if denominator else None,
                  strata=strata, edge_order=["left","top","right","bottom"])
    if detailed_images:
        result.update(paired_clipped_es_gt=coverage["paired_clipped_es_gt"],
                      paired_clipped_es_fraction=coverage["paired_clipped_es_gt"]/denominator if denominator else None,
                      clipped_edge_counts=edge_counts.tolist(),
                      clipped_edge_mean_absolute_error_px={
                          group: [float(error/count) if count else None for error, count in zip(errors, edge_counts)]
                          for group, errors in edge_errors.items()
                      })
    return result


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)
    print(path, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/paired-full-270783"))
    p.add_argument("--images", type=Path, default=Path("Images.zip"))
    p.add_argument("--labels", type=Path, default=Path("labels.zip"))
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--baseline", choices=("A","M","V"), default="A")
    p.add_argument("--compare", nargs="+", metavar="GROUP:BASELINE")
    p.add_argument("--diagnostics", action="store_true")
    args = p.parse_args()
    reference = json.loads((args.run/"metrics.json").read_text())
    comparisons = [item.split(":") for item in args.compare or [f"L:{args.baseline}"]]
    for pair in comparisons:
        if len(pair) != 2 or pair[0] == pair[1] or not all(g in reference["groups"] for g in pair):
            p.error(f"Invalid comparison {':'.join(pair)} for this run")
    groups = tuple(dict.fromkeys(group for pair in comparisons for group in pair))
    if args.samples < 2:
        p.error("--samples must be at least 2")
    paths = sorted((args.run/"predictions").glob("*.json"), key=lambda path: int(path.stem))
    if not paths or len(paths) != reference["val"]:
        p.error(f"Expected {reference['val']} per-image JSON files; found {len(paths)}")
    if args.diagnostics:
        write_json(args.run/"geometry_diagnostics.json", summarize_geometry(paths))
    cats = [dict(id=i+1, name=c) for i,c in enumerate(reference["classes"])]
    with zipfile.ZipFile(args.images) as images, zipfile.ZipFile(args.labels) as labels:
        blocks = read_matches(paths, images, labels, cats, groups)
    count = len(paths)
    original = np.ones(count, dtype=int)
    observed = {group: eval_metrics(blocks[group], original) for group in groups}
    for group in groups:
        expected = np.array([reference["groups"][group][m] for m in METRICS], dtype=float)
        np.testing.assert_allclose(observed[group], expected, atol=1e-6, rtol=0,
                                   err_msg=f"{group} does not reproduce metrics.json")
    rng = np.random.default_rng(args.seed)
    draws = {group: np.empty((args.samples,len(METRICS))) for group in groups}
    print("Verified original metrics. Resampling", count, "originals per draw", flush=True)
    for i in range(args.samples):
        counts = np.bincount(rng.integers(count, size=count), minlength=count)
        for group in groups:
            draws[group][i] = eval_metrics(blocks[group], counts)
        if (i+1)%10 == 0:
            print("bootstrap", i+1, "/", args.samples, flush=True)

    for group, baseline in comparisons:
        summary = dict(images=count, samples=args.samples, seed=args.seed, unit=f"AP points, {group} minus {baseline}",
                       method="paired original-image percentile bootstrap", metrics={})
        for j,m in enumerate(METRICS):
            delta = (draws[group] - draws[baseline])[:, j]
            finite = delta[np.isfinite(delta)]
            a, b = observed[baseline][j], observed[group][j]
            summary["metrics"][m] = {
                baseline: float(a) if np.isfinite(a) else None,
                group: float(b) if np.isfinite(b) else None,
                "delta": float(b-a) if np.isfinite(b-a) else None,
                "ci95": np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None,
                "valid_draws": len(finite),
            }
        stem = f"{baseline}{group}" if args.compare is None else f"{group}_vs_{baseline}"
        write_json(args.run/f"bootstrap_{stem}.json", summary)


if __name__ == "__main__":
    main()
