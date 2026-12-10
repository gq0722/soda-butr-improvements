"""Paired image bootstrap for frozen SODA-D A/L predictions (CPU only)."""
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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("runs/paired-full-270783"))
    p.add_argument("--images",type=Path,default=Path("Images.zip"))
    p.add_argument("--labels",type=Path,default=Path("labels.zip"))
    p.add_argument("--samples",type=int,default=1000)
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--baseline", choices=("A","M","V"), default="A")
    args=p.parse_args()
    baseline=args.baseline
    groups=(baseline,"L")
    if args.samples<2:
        p.error("--samples must be at least 2")
    reference=json.loads((args.run/"metrics.json").read_text())
    paths=sorted((args.run/"predictions").glob("*.json"),key=lambda p:int(p.stem))
    if not paths or len(paths)!=reference["val"]:
        p.error(f"Expected {reference['val']} per-image JSON files; found {len(paths)}")
    cats=[dict(id=i+1,name=c) for i,c in enumerate(reference["classes"])]
    with zipfile.ZipFile(args.images) as images, zipfile.ZipFile(args.labels) as labels:
        blocks=read_matches(paths,images,labels,cats,groups)
    count=len(paths)
    observed={}
    for group in groups:
        observed[group]=eval_metrics(blocks[group],np.ones(count,dtype=int))
        expected=[reference["groups"][group][m] for m in METRICS]
        np.testing.assert_allclose(observed[group],expected,atol=1e-6,rtol=0,
                                   err_msg=f"{group} does not reproduce metrics.json")
    delta=observed["L"]-observed[baseline]
    rng=np.random.default_rng(args.seed)
    draws=np.empty((args.samples,len(METRICS)))
    print("Verified original metrics. Resampling",count,"originals per draw",flush=True)
    for i in range(args.samples):
        counts=np.bincount(rng.integers(count,size=count),minlength=count)
        draws[i]=eval_metrics(blocks["L"],counts)-eval_metrics(blocks[baseline],counts)
        if (i+1)%10==0:
            print("bootstrap",i+1,"/",args.samples,flush=True)
    low,high=np.nanpercentile(draws,[2.5,97.5],axis=0)
    summary=dict(images=count,samples=args.samples,seed=args.seed,unit=f"AP points, L minus {baseline}",
                 method="paired original-image percentile bootstrap",metrics={})
    for j,m in enumerate(METRICS):
        summary["metrics"][m]=dict(**{baseline:observed[baseline][j]},L=observed["L"][j],delta=delta[j],
                                   ci95=[low[j],high[j]],valid_draws=int(np.isfinite(draws[:,j]).sum()))
    output=args.run/f"bootstrap_{baseline}L.json"
    tmp=output.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary,indent=2,allow_nan=False))
    tmp.replace(output)
    print(output, json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
