import argparse,json,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision.ops import batched_nms,box_iou
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
CLASSES=["people","rider","bicycle","motor","vehicle","traffic-sign","traffic-light","traffic-camera","warning-cone"]; TILE=800; STRIDE=650
def origins(n):
 e=max(0,n-TILE); return sorted(set(range(0,e,STRIDE))|{e})
def labels(z,split,n): return np.fromstring(z.read(f"labels/{split}/{n}.txt").decode(),sep=" ").reshape(-1,5)
def xyxy(r,w,h):
 if not len(r): return np.empty((0,5),dtype=np.float32)
 c,x,y,bw,bh=r.T; return np.stack(((x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h,c),1).astype(np.float32)
def extract(images,labels_zip,cache,split,limit):
 di,dl=cache/"images"/split,cache/"labels"/split; di.mkdir(parents=True,exist_ok=True); dl.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(images) as iz,zipfile.ZipFile(labels_zip) as lz:
  ns=sorted(Path(k).stem for k in lz.namelist() if k.startswith(f"labels/{split}/") and k.endswith(".txt")); ns=ns[:limit] if limit else ns
  for n in ns:
   p=di/f"{n}.jpg"; q=dl/f"{n}.txt"
   if not p.exists(): p.write_bytes(iz.read(f"{n}.jpg"))
   if not q.exists(): q.write_bytes(lz.read(f"labels/{split}/{n}.txt"))
 return ns
def tile(cache,names,split):
 out=cache/"tiles"; di,dl=out/"images"/split,out/"labels"/split; di.mkdir(parents=True,exist_ok=True); dl.mkdir(parents=True,exist_ok=True); meta={}
 for n in names:
  im=Image.open(cache/"images"/split/f"{n}.jpg").convert("RGB"); b=xyxy(np.loadtxt(cache/"labels"/split/f"{n}.txt",ndmin=2),im.width,im.height); ts=[]
  for y in origins(im.height):
   for x in origins(im.width):
    stem=f"{n}_{x}_{y}"; ip=di/f"{stem}.jpg"; lp=dl/f"{stem}.txt"
    if not ip.exists():
     im.crop((x,y,x+TILE,y+TILE)).save(ip,quality=95); lines=[]
     for l,t,r,d,c in b:
      l,t=max(l,x),max(t,y); r,d=min(r,x+TILE),min(d,y+TILE)
      if r>l and d>t: lines.append(f"{int(c)} {((l+r)/2-x)/TILE:.8f} {((t+d)/2-y)/TILE:.8f} {(r-l)/TILE:.8f} {(d-t)/TILE:.8f}")
     lp.write_text("\n".join(lines),encoding="utf-8")
    ts.append([stem,x,y])
  meta[n]={"width":im.width,"height":im.height,"tiles":ts}
 (out/f"{split}_meta.json").write_text(json.dumps(meta),encoding="utf-8")
def prepare(a):
 c=Path(a.cache); tr=extract(a.images,a.labels,c,"train",a.max_train); va=extract(a.images,a.labels,c,"val",a.max_val); tile(c,tr,"train"); tile(c,va,"val")
 y=c/"tiles"/"soda_d.yaml"; y.write_text(f"path: {y.parent.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnc: 9\nnames: {json.dumps(CLASSES)}\n")
def ed(r,w,h):
 o=r[6:8]; e=o+TILE; return list(zip([o[0]>0,o[1]>0,e[0]<w,e[1]<h],[r[0]-o[0],r[1]-o[1],e[0]-r[2],e[1]-r[3]]))
def groups(ds,w,h):
 out={k:[] for k in "AMVS"}
 if not ds:return out
 q=torch.tensor([[*d["box"],d["score"],d["class"],d["x"],d["y"]] for d in ds]); used=set(); pairs=[]
 for i in range(len(q)):
  if i in used:continue
  ca=[]
  for j in range(i+1,len(q)):
   if j in used or q[i,5]!=q[j,5] or torch.abs(q[i,6:8]-q[j,6:8]).max()>=TILE:continue
   ov=box_iou(q[i:i+1,:4],q[j:j+1,:4])[0,0]
   if ov>=.35:ca.append((float(ov),j))
  if ca:
   _,j=max(ca)
   if q[j,4]>q[i,4]:i,j=j,i
   used|={i,j}; pairs.append((i,j))
 pairs += [(i,None) for i in range(len(q)) if i not in used]
 for i,j in pairs:
  a=q[i]
  if j is None: vs={k:a[:4] for k in out}
  else:
   b=q[j]; m=(a[:4]+b[:4])/2; ea,eb=ed(a,w,h),ed(b,w,h); v=m.clone()
   for k in range(4):
    if ea[k][0] and ea[k][1]<=1 and not(eb[k][0] and eb[k][1]<=1):v[k]=b[k]
    elif eb[k][0] and eb[k][1]<=1 and not(ea[k][0] and ea[k][1]<=1):v[k]=a[k]
   da=torch.tensor([x[1] for x in ea]).clamp(0,TILE); db=torch.tensor([x[1] for x in eb]).clamp(0,TILE); s=(da*a[:4]+db*b[:4])/(da+db).clamp_min(1e-6); vs={"A":a[:4],"M":m,"V":v,"S":s}
  for k,b in vs.items():
   b=b.clone(); b[0::2].clamp_(0,w); b[1::2].clamp_(0,h); out[k].append({"box":b.tolist(),"score":float(a[4]),"class":int(a[5])})
 return out
def nms(rs):
 if not rs:return []
 b=torch.tensor([x["box"] for x in rs]); s=torch.tensor([x["score"] for x in rs]); c=torch.tensor([x["class"] for x in rs]); return [rs[int(i)] for i in batched_nms(b,s,c,.5)[:100]]
def evaluate(a):
 from ultralytics import YOLO
 c=Path(a.cache); meta=json.loads((c/"tiles"/"val_meta.json").read_text()); model=YOLO(a.weights); out=Path(a.output); out.mkdir(parents=True,exist_ok=True); records=[]
 for n,info in meta.items():
  ds=[]
  for stem,x,y in info["tiles"]:
   r=model.predict(str(c/"tiles"/"images"/"val"/f"{stem}.jpg"),imgsz=TILE,device=a.device,conf=a.conf,verbose=False)[0]
   for b,s,k in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist(),r.boxes.cls.cpu().tolist()):ds.append({"box":[b[0]+x,b[1]+y,b[2]+x,b[3]+y],"score":float(s),"class":int(k),"x":x,"y":y})
  rec={"image":n,"groups":{k:nms(v) for k,v in groups(ds,info["width"],info["height"]).items()}}; records.append(rec); (out/f"{n}.json").write_text(json.dumps(rec,separators=(",",":")))
 result=metrics(a,records); (out/"metrics.json").write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
def metrics(a,records):
 c=Path(a.cache); meta=json.loads((c/"tiles"/"val_meta.json").read_text()); data={"images":[],"annotations":[],"categories":[{"id":i+1,"name":n} for i,n in enumerate(CLASSES)],"info":{}}; aid=1
 with zipfile.ZipFile(a.labels) as z:
  for n,info in meta.items():
   data["images"].append({"id":int(n),"width":info["width"],"height":info["height"]})
   for l,t,r,d,k in xyxy(labels(z,"val",n),info["width"],info["height"]):data["annotations"].append({"id":aid,"image_id":int(n),"category_id":int(k)+1,"bbox":[l,t,r-l,d-t],"area":(r-l)*(d-t),"iscrowd":0});aid+=1
 coco=COCO();coco.dataset=data;coco.createIndex(); score={}
 for g in "AMVS":
  det=[{"image_id":int(r["image"]),"category_id":x["class"]+1,"bbox":[x["box"][0],x["box"][1],x["box"][2]-x["box"][0],x["box"][3]-x["box"][1]],"score":x["score"]} for r in records for x in r["groups"][g]]
  p=coco.loadRes(det); e=COCOeval(coco,p,"bbox"); e.params.areaRng.append([0,144]); e.params.areaRngLbl.append("extremely_small"); e.evaluate(); e.accumulate(); q=e.eval["precision"]; mean=lambda x:float(x[x>=0].mean()*100) if np.any(x>=0) else None
  score[g]={"AP":mean(q[:,:,:,0,-1]),"AP50":mean(q[0,:,:,0,-1]),"AP75":mean(q[5,:,:,0,-1]),"APeS":mean(q[:,:,:,4,-1]),"class_AP":[mean(q[:,:,i,0,-1]) for i in range(9)]}
 return {"detector":"YOLO11s","tile":TILE,"stride":STRIDE,"groups":score,"protocol":"converted SODA-D labels; official ignore regions not included"}
def train(a):
 from ultralytics import YOLO
 YOLO(a.model).train(data=str(Path(a.cache)/"tiles"/"soda_d.yaml"),imgsz=TILE,epochs=a.epochs,batch=a.batch,device=a.device,workers=a.workers,seed=a.seed,project=a.project,name=a.name,exist_ok=True,cache=False)
def main():
 p=argparse.ArgumentParser(); p.add_argument("--stage",choices=("prepare","train","eval","all"),default="all"); p.add_argument("--images",default="Images.zip"); p.add_argument("--labels",default="labels.zip"); p.add_argument("--cache",default="yolo_soda_cache"); p.add_argument("--weights",default="runs/yolo11s/seed41/weights/best.pt"); p.add_argument("--model",default="yolo11s.pt"); p.add_argument("--output",default="runs/yolo11s-geometry/seed41"); p.add_argument("--project",default="runs/yolo11s"); p.add_argument("--name",default="seed41"); p.add_argument("--device",default="0"); p.add_argument("--epochs",type=int,default=300); p.add_argument("--batch",type=int,default=8); p.add_argument("--workers",type=int,default=4); p.add_argument("--seed",type=int,default=41); p.add_argument("--max-train",type=int,default=0); p.add_argument("--max-val",type=int,default=0); p.add_argument("--conf",type=float,default=.001); a=p.parse_args()
 if a.stage in ("prepare","all"):prepare(a)
 if a.stage in ("train","all"):train(a)
 if a.stage in ("eval","all"):evaluate(a)
if __name__=="__main__":main()

