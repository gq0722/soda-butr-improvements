"""Common optimizer, EMA, calibration, held-out inference and CPU replay."""
import gc
import os
import time
from contextlib import closing

import torch
from torch.nn.utils import clip_grad_norm_

from aligned30.models import training
from cross_tile_geometry import apply_group_and_nms, geometry_controls, prepare_pairs
from soda_formal.data import require
from soda_formal.evaluate import metrics
from .data import EFFECTIVE, count, plan, prefetched, stream
from .model import ARMS, Fusion, auxiliary, build, center_maps


def save(path,obj):
    tmp = path.with_suffix('.partial')
    torch.save(obj,tmp)
    os.replace(tmp,path)


def read(path,device='cpu'):
    return torch.load(path,map_location=device,weights_only=True)


class Runner:
    def __init__(self,arm,weights,device='cuda'):
        self.device = device
        self.model,self.fn,self.opt = build(arm,weights,device)
        training(self.model)
        self.step = 0
        self.ema = {k:t.detach().clone() for k,t in self.model.named_parameters() if t.requires_grad}
        self.live = [p.detach() for p in self.model.parameters() if p.requires_grad]
        torch.manual_seed(42)

    def restore(self,path,key):
        saved = read(path)
        require(saved['key']==key,'checkpoint mismatch')
        self.model.load_state_dict(saved['model'])
        self.opt.load_state_dict(saved['optimizer'])
        self.step = saved['step']
        for k,t in self.ema.items():
            t.copy_(saved['ema'][k])
        torch.set_rng_state(saved['cpu'])
        if self.device=='cuda':
            torch.cuda.set_rng_state(saved['cuda'])
        return saved['within']

    def checkpoint(self,path,key,within):
        save(path,dict(key=key,model=self.model.state_dict(),optimizer=self.opt.state_dict(),
                       ema=self.ema,step=self.step,within=within,cpu=torch.get_rng_state(),
                       cuda=torch.cuda.get_rng_state() if self.device=='cuda' else None))

    def update(self,batch,micro,decay=1.):
        x,f,targets,_ = batch
        require(len(x)==EFFECTIVE and micro in (2,4,8,16),'bad effective batch')
        self.opt.zero_grad(set_to_none=True)
        factor = min(1.,(self.step+1)/500)*decay
        for group,lr in zip(self.opt.param_groups,(2e-5,2e-4)):
            group['lr'] = lr*factor
        if isinstance(self.model,Fusion):
            self.model.strength = .65*min(1.,self.step/1000)
        losses = []
        for i in range(0,EFFECTIVE,micro):
            j = i+micro
            device = self.device
            z = x[i:j].to(device,non_blocking=True).float().div_(255)
            # Same stream and random generator for both arms.
            shape = (len(z),1,1,1)
            contrast = torch.rand(shape,device=device)*.2+.9
            shift = torch.rand(shape,device=device)*.08-.04
            z = ((z-.5)*contrast+.5+shift).clamp_(0,1)
            t = [{k:v.to(device,non_blocking=True) for k,v in row.items()} for row in targets[i:j]]
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
                pred,out,_ = self.model(z,f[i:j].to(device,non_blocking=True),t)
                components = {}
                if isinstance(self.model,Fusion):
                    maps = center_maps(targets[i:j],*out[0].shape[-2:],device)
                    components = auxiliary(pred,out,maps,t)
                obj = sum(self.fn(pred,t).values())
                loss = (obj+sum(components.values()))*(micro/EFFECTIVE)
            losses.append(torch.stack([loss.detach()]+[v.detach()*micro/EFFECTIVE for v in components.values()]))
            loss.backward()
            del pred,out,components,obj,loss
        norm = clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
        self.opt.step()
        self.step += 1
        torch._foreach_lerp_(list(self.ema.values()), self.live, max(.0005,10./(10+self.step)))
        vals = torch.stack(losses).sum(0)
        require(torch.isfinite(vals).all().item(),'non-finite loss')
        return dict(zip(['total','scale','cut','rank'],vals.tolist())),float(norm)


@torch.no_grad()
def infer(model,batch,device='cuda'):
    x,f,_,meta = batch
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
        p,_,_ = model(x.to(device,non_blocking=True).float()/255,f.to(device,non_blocking=True))
    scores,cls = p['pred_logits'].float().sigmoid().max(-1)
    b = p['pred_boxes'].float()
    xy = b[:,:,:2]*800
    radius = b[:,:,2:]*400
    box = torch.cat([xy-radius,xy+radius],-1).clamp_(0,800)
    rows = torch.cat([box,scores[...,None],cls[...,None].float()],-1).cpu()
    require(torch.isfinite(rows).all(),'nonfinite prediction')
    return rows


def select(probes):
    candidates = []
    for m in (2,4,8,16):
        rows = [x for x in probes if x['micro']==m and x.get('ok')]
        if {r['arm'] for r in rows}==set(ARMS):
            candidates.append((sum(r['step_s'] for r in rows),m))
    require(candidates,'no common microbatch fits the reserved memory')
    return min(candidates)[1]


def attempt(arm,pre,m,blocks,limit,check):
    runner = Runner(arm,pre)
    torch.cuda.reset_peak_memory_stats()
    # Warm-up, with real positive and negative tiles, including an optimizer step.
    runner.update(blocks[0],m)
    torch.cuda.synchronize()
    start = time.monotonic()
    for batch in blocks[1:]:
        check()
        runner.update(batch,m)
    torch.cuda.synchronize()
    elapsed = (time.monotonic()-start)/(len(blocks)-1)
    runner.model.eval()
    def evaluate_batch(batch):
        x,f,t,meta = batch
        for i in range(0,EFFECTIVE,m):
            infer(runner.model,(x[i:i+m],f[i:i+m],t[i:i+m],meta[i:i+m]))
    evaluate_batch(blocks[0])
    torch.cuda.synchronize()
    start = time.monotonic()
    for batch in blocks[1:]:
        evaluate_batch(batch)
    torch.cuda.synchronize()
    per_tile = (time.monotonic()-start)/((len(blocks)-1)*EFFECTIVE)
    peak = torch.cuda.max_memory_allocated()
    return dict(arm=arm,micro=m,ok=peak<limit*.90,peak_MiB=round(peak/2**20),
                step_s=elapsed,eval_s_per_tile=per_tile)


def calibrate(data,tr,images,pre,workers,limit,check):
    probes = []
    # Time the positive-enriched part of training. The probes are discarded.
    blocks = plan(data,tr,2)
    with closing(prefetched(stream(data,images,blocks,2,EFFECTIVE,workers))) as source:
        batches = [next(source) for _ in range(9)]
    require(any(len(t['labels']) for b in batches for t in b[2]),'empty probes')
    for m in (8,4,16,2):
        if m==16 and sum(r['micro']==8 and r.get('ok',False) for r in probes)<2:
            continue
        if m==2 and sum(r['micro']==4 and r.get('ok',False) for r in probes)==2:
            continue
        for arm in ARMS:
            check()
            try:
                obs = attempt(arm,pre,m,batches,limit,check)
            except torch.cuda.OutOfMemoryError:
                obs = dict(arm=arm,micro=m,ok=False,oom=True)
            gc.collect()
            torch.cuda.empty_cache()
            print('PROBE',obs,flush=True)
            probes.append(obs)
    micro = select(probes)
    return dict(micro=micro,probes=probes)


def load_ema(arm,path,key,pre,device='cuda'):
    model,_,opt = build(arm,pre,device)
    del opt
    state = read(path)
    require(state['key']==key,'wrong evaluation weights')
    model.load_state_dict({**state['model'],**state['ema']},strict=True)
    model.eval()
    return model


def detection_rows(raw,meta,data):
    n,x,y = meta
    w,h = data[n][:2]
    v = raw[raw[:,4]>=.02].clone()
    v[:,[0,2]] = (v[:,[0,2]]+x).clamp(0,w)
    v[:,[1,3]] = (v[:,[1,3]]+y).clamp(0,h)
    return v[(v[:,2:4]>v[:,:2]).all(1)]


def predictions(model,data,names,images,micro,workers,folder,check):
    # Each shard has a complete set of original images. Never split an image across files.
    # Use a fixed 128-image boundary for both arms, including the BUTR batch maximum.
    folder.mkdir(exist_ok=True)
    for start in range(0,len(names),128):
        subset = names[start:start+128]
        path = folder/f'val-{start:05}.pt'
        check()
        if path.exists():
            continue
        groups = {n:[] for n in subset}
        blocks = plan(data,subset,0)
        with closing(prefetched(stream(data,images,blocks,0,micro,workers))) as source:
            for batch in source:
                check()
                rows = infer(model,batch)
                for raw,meta in zip(rows,batch[-1]):
                    groups[meta[0]].append(detection_rows(raw,meta,data))
        require(sum(map(len,groups.values()))==count(blocks),'missing predictions')
        save(path,groups)
        print('VALIDATED',folder.name,start+len(subset),flush=True)


def replay(data,names,folder,group,check):
    require(group in ('A','S'),'unknown geometry')
    gt = dict(images=[],annotations=[],categories=[dict(id=i+1,name=str(i)) for i in range(9)],info={})
    results = []
    for start in range(0,len(names),128):
        check()
        groups = read(folder/f'val-{start:05}.pt')
        require(list(groups)==names[start:start+128],'wrong validation IDs')
        for n,tiles in groups.items():
            w,h,b,c,coords,_ = data[n]
            require(len(tiles)==len(coords),'missing tile')
            gt['images'].append(dict(id=int(n),width=w,height=h))
            for (l,t,r,bot),cat in zip(b.tolist(),c.tolist()):
                gt['annotations'].append(dict(id=len(gt['annotations'])+1,image_id=int(n),
                    category_id=cat+1,bbox=[l,t,r-l,bot-t],area=(r-l)*(bot-t),iscrowd=0))
            rows = torch.cat(tiles)
            pairs = prepare_pairs(tiles,coords,tile_size=800) if group=='S' else []
            boxes = geometry_controls(rows,pairs,w,h,sweep=False,tile_size=800) if len(pairs) else {}
            for row in apply_group_and_nms(rows,pairs,group,boxes,w,h):
                row['image_id'] = int(n)
                results.append(row)
    require(len(gt['images'])==5017 and len(gt['annotations'])==56050,'partial validation')
    return metrics(gt,results)
