"""Original-image group A. Only local converted labels, not the official test."""
import json, itertools
import torch
import numpy as np
from torch.utils.data import DataLoader
from .data import collate
from cross_tile_geometry import apply_group_and_nms

def decode(p,b,x,y,w,h):
    scores,classes=p.float().sigmoid().max(1)
    if not torch.isfinite(b).all() or not torch.isfinite(scores).all():raise ValueError('non-finite predictions')
    ctr=b[:,:2].float()*800
    radius=b[:,2:].float()*400
    rect=torch.cat((ctr-radius,ctr+radius),1).clamp(0,800)
    rect+=rect.new_tensor([x,y,x,y])
    rect[:,::2].clamp_(0,w)
    rect[:,1::2].clamp_(0,h)
    ok=(scores>=.02)&(rect[:,2:]>rect[:,:2]).all(1)
    return torch.cat((rect,scores[:,None],classes.float()[:,None]),1)[ok].cpu()

def metrics(gt,det):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ref=COCO()
    ref.dataset=gt
    ref.createIndex()
    if det:pred=ref.loadRes(det)
    else:
        pred=COCO()
        pred.dataset=dict(gt,annotations=[])
        pred.createIndex()
    ev=COCOeval(ref,pred,'bbox')
    ev.params.areaRng.append([0,144])
    ev.params.areaRngLbl.append('extremely_small')
    ev.evaluate()
    ev.accumulate()
    q=ev.eval['precision']
    def mean(a):
        return float(a[a>=0].mean()*100) if (a>=0).any() else None
    return dict(AP=mean(q[:,:,:,0,-1]),AP50=mean(q[0,:,:,0,-1]),AP75=mean(q[5,:,:,0,-1]),
                APeS=mean(q[:,:,:,4,-1]),classes=[mean(q[:,:,k,0,-1]) for k in range(9)])

@torch.no_grad()
def evaluate(model,ds,device,guard,dest):
    model.eval()
    gt=dict(images=[],annotations=[],categories=[dict(id=i+1,name=str(i)) for i in range(9)],info={})
    det=[]
    iterator=iter(DataLoader(ds,batch_size=2,collate_fn=collate,num_workers=0))
    def stream():
        for x,flags,_,meta in iterator:
            guard.before()
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
                p,_,_=model(x.to(device).float()/255,flags.to(device))
            for (n,ox,oy),logits,b in zip(meta,p['pred_logits'],p['pred_boxes']):
                yield n,decode(logits,b,ox,oy,*ds.sizes[n])
            guard.after()
    for n,items in itertools.groupby(stream(),lambda v:v[0]):
        rows=torch.cat([r for _,r in items])
        w,h=ds.sizes[n]
        gt['images'].append(dict(id=int(n),width=w,height=h))
        _,boxes,cats=ds.load(n)
        for (l,t,r,b),cat in zip(boxes.tolist(),cats.tolist()):
            gt['annotations'].append(dict(id=len(gt['annotations'])+1,image_id=int(n),
                category_id=cat+1,bbox=[l,t,r-l,b-t],area=(r-l)*(b-t),iscrowd=0))
        for row in apply_group_and_nms(rows,[], 'A',None,w,h):
            row['image_id']=int(n)
            det.append(row)
    if len(gt['images'])!=len(ds.names):raise ValueError('incomplete evaluation')
    (dest/'predictions_A.json').write_text(json.dumps(det,separators=(',',':')))
    return dict(images=len(ds.names),tiles=len(ds),group='A',protocol='converted, integer xyxy, no official ignore regions',
                **metrics(gt,det))
