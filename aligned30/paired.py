"""Cluster bootstrap of COCO AP differences from saved image-space detections, CPU only."""
import argparse
import json
import os
import zipfile
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from soda_formal.data import manifests,boxes_for,require

REPO=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('SODA_HOME',REPO/'.soda-screen30')).resolve()


def ground_truth():
    labels=REPO/'labels.zip'
    sizes,ids=manifests(labels)
    images=[]
    annotations=[]
    with zipfile.ZipFile(labels) as z:
        for n in ids['fastdev']:
            w,h=sizes[n]
            images.append(dict(id=int(n),width=w,height=h))
            b,c=boxes_for(z.read(f'labels/train/{n}.txt'),w,h)
            for (l,t,r,d),cat in zip(b.tolist(),c.tolist()):
                annotations.append(dict(id=len(annotations)+1,image_id=int(n),category_id=cat+1,
                    area=(r-l)*(d-t),iscrowd=0,bbox=[l,t,r-l,d-t]))
    return dict(images=images,annotations=annotations,info={},
                categories=[dict(id=k,name=str(k)) for k in range(1,10)])


def events(gt,detections,diagnostic=None):
    # COCO matches are within (image,category). Keep the maxDet=100 matches once.
    ref=COCO()
    ref.dataset=gt
    ref.createIndex()
    if detections:pred=ref.loadRes(detections)
    else:
        pred=COCO()
        pred.dataset=dict(gt,annotations=[])
        pred.createIndex()
    ev=COCOeval(ref,pred,'bbox')
    ev.params.areaRng=[[0,1e10],[0,144]]
    ev.params.areaRngLbl=['all','extremely_small']
    ev.params.maxDets=[100]
    ev.evaluate()
    ev.accumulate()
    n=len(gt['images'])
    records=np.array(ev.evalImgs,dtype=object).reshape(-1,2,n)
    if diagnostic is not None:
        # Fixed operating point on original images; no claim about decoder internals.
        for a,prefix in enumerate(('all','tiny')):
            tp=fp=total=0
            for r in records[:,a,:].flat:
                if not r:continue
                keep=(np.asarray(r['dtScores'])>=.25)&(r['dtIgnore'][0]==0)
                hit=(r['dtMatches'][0]>0)
                total+=int((r['gtIgnore']==0).sum())
                tp+=int((keep&hit).sum())
                fp+=int((keep&~hit).sum())
            if total:diagnostic[prefix+'_recall50_at_025']=100*tp/total
            if a==0:diagnostic['fp_per_image_iou50_at_025']=fp/n
    results=[]
    for a in (0,1):
        categories=[]
        for rows in records[:,a,:]:
            counts=np.array([int((r['gtIgnore']==0).sum()) if r else 0 for r in rows])
            if not counts.sum():continue
            idx=np.repeat(np.arange(n),[len(r['dtScores']) if r else 0 for r in rows])
            scores=np.array([v for r in rows if r for v in r['dtScores']])
            order=np.argsort(-scores,kind='mergesort')
            hits=np.concatenate([r['dtMatches']>0 for r in rows if r],axis=1)
            use=np.concatenate([~r['dtIgnore'].astype(bool) for r in rows if r],axis=1)
            parts=[]
            for t in range(10):
                kept=order[use[t,order]]
                parts.append((idx[kept],np.nonzero(hits[t,kept])[0]))
            categories.append((counts,parts))
        results.append(categories)
    return results


RECALL=np.linspace(0,1,101)


def ap(categories,weight):
    # Frequency weights preserve the original score tie order. No tile resampling.
    total=0.
    for counts,parts in categories:
        n=counts@weight
        if not n:return np.nan
        for indices,tp in parts:
            if not len(tp):continue
            mult=weight[indices]
            tp=tp[mult[tp]>0]
            if not len(tp):continue
            hit=np.cumsum(mult[tp])
            ranks=np.cumsum(mult)[tp]
            precision=np.maximum.accumulate((hit/(ranks+np.spacing(1)))[::-1])[::-1]
            k=np.searchsorted(hit/n,RECALL,side='left')
            total+=precision[k[k<len(hit)]].sum()
    return total*100/(101*10*len(categories))


def load(mode,seed,epoch,gt):
    base=ROOT/'aligned30'/f'seed{seed}'/mode/f'e{epoch}'
    old=seed==42 and epoch==1 and mode in ('G0','G3v','G3o','H11','G3m')
    if old:base=ROOT/'worker42'/'runs'/f'screen_{mode}_s42'
    done=json.loads((base/'done.json').read_text())
    c=done['config']
    require(c['stage']=='screen' and c['mode']==mode and c['seed']==seed and
            c['total']==4548*epoch and c['train']==3344 and c['tiles']==72760 and
            c['effective']==16 and c['manifest']=='45abe5fd9ee1fa6ee0278b33368fa4114e8612d6cef17d1e258bdf7ee6e09d13','unmatched comparison')
    if old:require(done['step']==4548 and done['result']['group']=='A','incomplete run')
    r=done['result'] if old else done['metrics']
    diagnostic={}
    data=events(gt,json.loads((base/'predictions_A.json').read_text()),diagnostic)
    for cats,key in zip(data,('AP','APeS')):
        nominal=ap(cats,np.ones(len(gt['images']),dtype=int))
        require(abs(nominal-r[key])<.001,f'{mode} {key} failed replay: {nominal} vs {r[key]}')
    return data,diagnostic


def main():
    p=argparse.ArgumentParser()
    p.add_argument('left')
    p.add_argument('right')
    p.add_argument('--seed',type=int,choices=(41,42,43),default=42)
    p.add_argument('--epoch',type=int,choices=(1,2,3,4,5),default=1)
    p.add_argument('--draws',type=int,default=1000)
    a=p.parse_args()
    require(a.left!=a.right and a.left.isalnum() and a.right.isalnum() and a.draws>=100,'invalid pair')
    gt=ground_truth()
    n=len(gt['images'])
    x,dx=load(a.left,a.seed,a.epoch,gt)
    y,dy=load(a.right,a.seed,a.epoch,gt)
    rng=np.random.default_rng(20261223)
    weights=rng.multinomial(n,np.full(n,1/n),a.draws)
    out=dict(left=a.left,right=a.right,seed=a.seed,epoch=a.epoch,images=n,draws=a.draws,
             method='image frequency bootstrap, paired, fixed category support, score ties in input order')
    out['diagnostic']={a.left:dx,a.right:dy}
    for k,key in enumerate(('AP','APeS')):
        def diff(w):return ap(x[k],w)-ap(y[k],w)
        values=np.array([diff(w) for w in weights])
        valid=values[np.isfinite(values)]
        require(len(valid)>=a.draws*.95,'too many missing-category resamples')
        out[key]=dict(delta=diff(np.ones(n,dtype=int)),interval95=np.percentile(valid,[2.5,97.5]).tolist(),
                      valid=len(valid),classes=len(x[k]))
    dest=REPO/'aligned30_results'/f'seed{a.seed}'/f'e{a.epoch}'
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/f'paired_{a.left}_{a.right}.json'
    text=json.dumps(out,indent=2,allow_nan=False)
    if path.exists():require(path.read_text()==text,'conflicting paired report')
    else:
        temp=path.with_suffix('.tmp')
        temp.write_text(text)
        os.replace(temp,path)
    print(text)


if __name__=='__main__':main()
