import argparse, hashlib, io, json, random, time, zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.ops import batched_nms, box_convert, box_iou, roi_align
from torchvision.transforms.functional import pil_to_tensor
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from src.core import YAMLConfig

parser=argparse.ArgumentParser(description="Frozen BUTR-S cross-tile experiments")
parser.add_argument("--images",default="Images.zip")
parser.add_argument("--checkpoint",default="snapshot.pt")
mode=parser.add_mutually_exclusive_group()
mode.add_argument("--geometry-sweep", action="store_true", help="Evaluate seven training-free geometry controls")
mode.add_argument("--geometry-reference", type=Path, help="Evaluate A/M/V/L with a completed paired-full run")
mode.add_argument("--paired-full", action="store_true", help="Full-data paired localization and quality factorial")
parser.add_argument("--train-images",type=int,default=None)
parser.add_argument("--val-images",type=int,default=0,help="0 = entire validation split")
parser.add_argument("--device",default="cuda")
parser.add_argument("--seed",type=int,default=41)
parser.add_argument("--out",default="results")
args=parser.parse_args()
if args.train_images is None:
    args.train_images=0 if args.paired_full or args.geometry_reference or args.geometry_sweep else 512
assert args.train_images>=0 and args.val_images>=0
torch.set_num_threads(2)
torch.manual_seed(args.seed)
device=torch.device(args.device)
cfg=YAMLConfig("configs/models/BUTR-S-VisDrone.yml",num_classes=9,HGNetv2={"pretrained":False})
model=cfg.model.eval().to(device).requires_grad_(False)
ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
model.load_state_dict(ck["model"],strict=True)
step=ck.get("step")
del ck
post=cfg.postprocessor.to(device).eval()
d=model.decoder
assert d.query_select_method=="default"
original_select=d._select_topk
images=zipfile.ZipFile(args.images)
labels=zipfile.ZipFile("labels.zip")
rng=random.Random(args.seed)
def names(split,limit):
    ids=sorted(Path(k).stem for k in labels.namelist() if k.startswith("labels/"+split+"/"))
    rng.shuffle(ids)
    return ids[:limit] if limit else ids
train=names("train",args.train_images)
val=names("val",args.val_images)
if args.geometry_sweep:
    train = []
assert not set(train)&set(val)
work=Path(args.out)
work.mkdir(parents=True,exist_ok=True)
def read(split,name):
    im=Image.open(io.BytesIO(images.read(name+".jpg"))).convert("RGB")
    rows=np.fromstring(labels.read(f"labels/{split}/{name}.txt").decode(),sep=" ").reshape(-1,5)
    boxes=box_convert(torch.tensor(rows[:,1:],dtype=torch.float32),"cxcywh","xyxy")*torch.tensor([*im.size,*im.size])
    return im,boxes,torch.tensor(rows[:,0],dtype=torch.long)
def axis(n):
    end=max(0,n-800)
    return sorted(set(range(0,end,650))|{end})
def crop(im,x,y):
    return pil_to_tensor(im.crop((x,y,x+800,y+800)))[None].to(device).float()/255
def wh(b):
    return (b[:,2:]-b[:,:2]).clamp(min=1)
def scale(b):
    return wh(b).repeat(1,2)
def pooled(f,b):
    return roi_align(f,[b.to(device)],(3,3),spatial_scale=f.shape[-1]/800,aligned=True).flatten(1)
def matches(a,b):
    # Mutual best IoU with identical classes yields one-to-one correspondence.
    if len(a)==0 or len(b)==0:return []
    iou=box_iou(a[:,:4],b[:,:4]).nan_to_num()
    iou[a[:,5,None]!=b[None,:,5]]=0
    score,j=iou.max(1)
    i=torch.arange(len(a))
    good=(score>=0.35)&(iou.argmax(0)[j]==i)
    return list(zip(i[good].tolist(),j[good].tolist()))
def associate(groups,coords):
    used=set();pairs=[]
    for i,(x,y) in enumerate(coords):
        for j in range(i):
            u,v=coords[j]
            if abs(x-u)>=800 or abs(y-v)>=800:continue
            for a,b in matches(groups[i],groups[j]):
                if (i,a) in used or (j,b) in used:continue
                used.update([(i,a),(j,b)]);pairs.append((i,a,j,b))
    return pairs
def bounds(box,xy):
    l,t,r,b=box[:4].tolist();x,y=xy
    return torch.tensor([l-x,t-y,x+800-r,y+800-b])
def select(mem,logits,anchors,k):
    score,cls=logits[0].sigmoid().max(-1)
    orig=logits[0].amax(-1).topk(k).indices
    if state["capture"]:
        expanded=logits[0].amax(-1).topk(min(k+24,len(score))).indices
        extra=expanded[~torch.isin(expanded,orig)][:24]
        indexes=torch.cat((orig,extra))
        bb=(d.enc_bbox_head(mem[:,indexes])+anchors[:,indexes]).sigmoid()[0]
        boxes=box_convert(bb,"cxcywh","xyxy")*800+state["offset"].to(device)
        state["meta"]=(torch.cat([boxes,score[indexes,None],cls[indexes,None]],1).cpu(),indexes.cpu(),k)
        return original_select(mem,logits,anchors,k)
    idx=state["chosen"].to(device)
    assert len(idx)==k and len(idx.unique())==k
    return mem[:,idx],logits[:,idx],anchors[:,idx]
state={}
d._select_topk=select
def detect(im,xy,chosen=None):
    x,y=xy;off=torch.tensor([x,y,x,y])
    state.update(capture=chosen is None,offset=off,chosen=chosen)
    p=post(model(crop(im,x,y)),torch.tensor([[800,800]],device=device))[0]
    b=p["boxes"].clamp(0,800).cpu()+off
    b[:,0::2].clamp_(0,im.width);b[:,1::2].clamp_(0,im.height)
    return torch.cat((b,p["scores"][:,None].cpu(),p["labels"][:,None].cpu()),1)
def merge(groups):
    det=torch.cat(groups)
    return det[batched_nms(det[:,:4],det[:,4],det[:,5].long(),0.5)]
def fuse(groups):
    # WBF within class. Singletons keep their confidence.
    det=torch.cat(groups)
    out=[]
    for c in det[:,5].unique():
        rows=det[(det[:,5]==c)&(det[:,4]>=0.001)]
        rows=rows[rows[:,4].argsort(descending=True)]
        clusters=[]; weights=[]; counts=[]
        boxes=torch.empty((len(rows),4))
        for row in rows:
            k=len(clusters)
            idx=-1
            if k:
                sim=box_iou(row[None,:4],boxes[:k])[0].nan_to_num()
                if sim.max()>0.5:idx=int(sim.argmax())
            if idx<0:
                boxes[k]=row[:4];clusters.append(row.clone());weights.append(float(row[4]));counts.append(1)
            else:
                w=float(row[4]);boxes[idx]=(boxes[idx]*weights[idx]+row[:4]*w)/(weights[idx]+w)
                weights[idx]+=w;counts[idx]+=1
                clusters[idx][:4]=boxes[idx];clusters[idx][4]=weights[idx]/counts[idx]
        out.extend(clusters)
    return torch.stack(out) if out else det[:0]
def refine(im,groups,coords,random_order,seed):
    out=[g.clone() for g in groups]
    confident=[torch.where(g[:,4]>=0.03)[0] for g in groups]
    subsets=[g[ids] for g,ids in zip(groups,confident)]
    candidates=[]
    for i,a,j,b in associate(subsets,coords):
        p,q=subsets[i][a],subsets[j][b]
        visible=(bounds(p,coords[i])>1)&(bounds(q,coords[j])>1)
        if not visible.any():continue
        error=((p[:4]-q[:4]).abs()/scale(p[None,:4])[0])[visible].mean().item()
        if bounds(q,coords[j]).min()>bounds(p,coords[i]).min():i,a=j,b
        candidates.append((error,i,int(confident[i][a])))
    if random_order:random.Random(seed).shuffle(candidates)
    else:candidates.sort(reverse=True)
    chosen=candidates[:16]
    for i in sorted({v[1] for v in chosen}):
        ids=[v[2] for v in chosen if v[1]==i]
        x,y=coords[i];off=torch.tensor([x,y,x,y])
        b=(out[i][ids,:4]-off).to(device)
        f=model.backbone(crop(im,x,y))[0]
        refined=(b+head(pooled(f,b))*0.4*scale(b)).clamp(0,800).cpu()+off
        refined[:,0::2].clamp_(0,im.width);refined[:,1::2].clamp_(0,im.height)
        valid=(refined[:,2:]>refined[:,:2]).all(1)
        out[i][torch.tensor(ids)[valid],:4]=refined[valid]
    return merge(out),len(chosen)

def gt_hits(det,gt,cl,threshold):
    good=torch.zeros(len(gt),dtype=torch.bool)
    for c in cl.unique():
        g=(cl==c).nonzero().flatten()
        subset=det[(det[:,5]==c)&(det[:,4]>=threshold)]
        if len(subset):
            good[g]=box_iou(gt[g],subset[:,:4]).amax(1)>=0.5
    return good

def measure(gtdata,group):
    coco=COCO()
    coco.dataset=gtdata;coco.createIndex()
    dets=[]
    for path in sorted((work/"predictions").glob("*.json")):
        data=json.loads(path.read_text())
        dets.extend(data[group])
    if dets:
        predictions = coco.loadRes(dets)
    else:
        predictions = COCO()
        predictions.dataset = dict(gtdata, annotations=[])
        predictions.createIndex()
    ev=COCOeval(coco,predictions,"bbox")
    ev.params.areaRng.append([0,144]);ev.params.areaRngLbl.append("extremely_small")
    ev.evaluate();ev.accumulate();ev.summarize()
    p=ev.eval["precision"]
    def mean(x):
        v=x[x>=0]
        return float(v.mean()*100) if len(v) else None
    return dict(AP=mean(p[:,:,:,0,-1]),AP50=mean(p[0,:,:,0,-1]),AP75=mean(p[5,:,:,0,-1]),APeS=mean(p[:,:,:,4,-1]),class_AP=[mean(p[:,:,i,0,-1]) for i in range(p.shape[2])])

classes=["people","rider","bicycle","motor","vehicle","traffic-sign","traffic-light","traffic-camera","warning-cone"]
if args.paired_full or args.geometry_reference or args.geometry_sweep:
    # Decode unmodified BUTR proposals; all four arms share exactly these rows.
    d._select_topk=original_select
    from paired_full import run
    run(args,train,val,work,read,axis,detect,merge,measure,classes)
    raise SystemExit(0)
head=nn.Sequential(nn.LazyLinear(96),nn.ReLU(),nn.Linear(96,4),nn.Tanh()).to(device)
optim=torch.optim.AdamW(head.parameters(),lr=0.0005)
updates=0
for n in train:
    im,gt,cl=read("train",n)
    grid=[(x,y) for y in axis(im.height) for x in axis(im.width)]
    rng.shuffle(grid)
    for x,y in grid:
        g=gt-torch.tensor([x,y,x,y])
        g=g[(g[:,:2]>=0).all(1)&(g[:,2:]<=800).all(1)]
        if not len(g):continue
        g=g.repeat(3,1).to(device)
        b=(g+(torch.rand_like(g)-0.5)*scale(g)*0.45).clamp(0,800)
        keep=(b[:,2:]>b[:,:2]).all(1)
        if not keep.any():continue
        g,b=g[keep],b[keep]
        with torch.no_grad():f=model.backbone(crop(im,x,y))[0]
        pred=head(pooled(f,b))*0.4
        loss=nn.functional.smooth_l1_loss(pred,(g-b)/scale(b),beta=0.05)
        optim.zero_grad();loss.backward();optim.step()
        updates+=1
        break
assert updates>0,"No train ROIs"
torch.save(head.state_dict(),work/"refiner.pt")
gtdata=dict(info={},images=[],annotations=[],categories=[dict(id=i+1,name=n) for i,n in enumerate(classes)])
predpath=work/"predictions"
predpath.mkdir(exist_ok=False)
head.eval()
with torch.no_grad():
    for nth,n in enumerate(val,1):
        start=time.monotonic()
        im,gt,cl=read("val",n)
        gtdata["images"].append(dict(id=int(n),width=im.width,height=im.height))
        for box,c in zip(gt.tolist(),cl.tolist()):
            l,t,r,b=box
            gtdata["annotations"].append(dict(id=len(gtdata["annotations"])+1,image_id=int(n),category_id=c+1,bbox=[l,t,r-l,b-t],area=(r-l)*(b-t),iscrowd=0))
        coords=[(x,y) for y in axis(im.height) for x in axis(im.width)]
        base=[];meta=[]
        for xy in coords:
            base.append(detect(im,xy));meta.append(state["meta"])
        # Use the last 24 selected and first 24 discarded candidates.
        windows=[g[max(0,k-24):] for g,ids,k in meta]
        links=associate(windows,coords)
        boosts=[{} for _ in coords]
        potentials=torch.zeros(len(gt),dtype=torch.bool)
        for i,a,j,b in links:
            p,q=windows[i][a],windows[j][b]
            if bounds(q,coords[j]).min()>bounds(p,coords[i]).min():
                i,j=j,i;a,b=b,a;p,q=q,p
            pos=max(0,meta[i][2]-24)+a
            if pos>=meta[i][2]:
                boosts[i][pos]=0.25*float(q[4])
                if len(gt):
                    same=(cl==int(p[5]))&(cl==int(q[5]))
                    potentials|=same&(box_iou(gt,p[None,:4])[:,0]>=0.5)&(box_iou(gt,q[None,:4])[:,0]>=0.5)
        changed=0; ranked=[]
        for xy,det,(g,ids,k),bonus in zip(coords,base,meta,boosts):
            if not bonus:
                ranked.append(det);continue
            score=g[:,4].clone()
            for pos,add in bonus.items():score[pos]+=add
            top=score.argsort(descending=True,stable=True)[:k]
            replaced=int((top>=k).sum())
            changed+=replaced
            ranked.append(detect(im,xy,ids[top]) if replaced else det)
        A=merge(base);C=merge(ranked)
        D,nD=refine(im,base,coords,False,args.seed+int(n))
        E,nE=refine(im,base,coords,True,args.seed+int(n))
        F,nF=refine(im,ranked,coords,False,args.seed+int(n))
        assert nD==nE
        hits=gt_hits(A,gt,cl,0.05)
        record=dict(image=n,replacements=changed,matched_pairs=len(links),refined_D=nD,refined_F=nF,
                    proxy_missed=int((~hits).sum()),oracle_pair_covered=int((potentials&~hits).sum()))
        for key,det in zip("ABCDEF",[A,fuse(base),C,D,E,F]):
            rows=[]
            for c in range(9):
                ds=det[det[:,5]==c]
                for l,t,r,b,score,_ in ds[ds[:,4].argsort(descending=True)[:100]].tolist():
                    rows.append(dict(image_id=int(n),category_id=c+1,bbox=[l,t,r-l,b-t],score=score))
            record[key]=rows
        record["combined_seconds"]=time.monotonic()-start
        (predpath/(n+".json")).write_text(json.dumps(record))
        print("validation",nth,len(val),"replacements",changed,"refined",nD,flush=True)
summary=dict(step=step,train_images=len(train),training_updates=updates,val_images=len(val),classes=classes,protocol="converted SODA-D validation without ignore regions",groups={key:measure(gtdata,key) for key in "ABCDEF"})
(work/"metrics.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)

