"""Run one endpoint. Never write a byte to the original screen30 run folders."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

from soda_formal.adaptive import split_cpu
from soda_formal.data import Tiles,IMAGE_HASH,require,digest
from soda_formal.evaluate import evaluate
from soda_formal.guard import Guard,Pause,WORK
from soda_formal.model import PRETRAIN_SHA
from soda_formal.train import (IMAGES,LABELS,PRE,stamp,save,restore,make_loader,optimize,write_json)
from .models import build,training,YOLO,Y_SHA,MODES,Y_VERSION
from .protocol import (STEPS,TORCH,ORIGINAL,ROOT,EPOCHS,FORMAT,SPLIT,code,data,legacy,read,
                       directory,publish,result,pack,check)

Y_PATH=Path(os.environ.get('SODA_YOLO_WEIGHTS',ROOT.parent/'yolo11s.pt')).resolve()


def run(a):
    a.current=2
    mode,seed,epoch=a.mode,a.seed,a.epoch
    is_y=mode in YOLO
    # Dynamic query budgets depend on neighbours. YOLO uses live BN on new layers.
    # Fix pairs for both cases, preserve the original G0 scheduling elsewhere.
    cap=2 if is_y or mode=='BUTR' else a.cap
    guard=Guard(True,cap)
    require(str(torch.__version__)==TORCH,'torch must match seed42 reference '+TORCH)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA BF16 required')
    guard.budget(2)
    proof=read(ROOT/'verified.json')
    require(proof==dict(stamp=stamp(IMAGES),sha256=IMAGE_HASH),'changed Images.zip')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    sizes,tr,va=data()
    ds=Tiles(IMAGES,LABELS,sizes,tr)
    val=Tiles(IMAGES,LABELS,sizes,va)
    require(len(ds)==72760 and len(val)==11136,'tile count')
    out=directory(seed,mode)
    out.mkdir(parents=True,exist_ok=True)
    version=code()
    model,fn,opt=build(mode,Y_PATH if is_y else PRE,'cuda')
    config=dict(mode=mode,seed=seed,stage='screen',train=len(tr),tiles=len(ds),effective=16,
                validation=len(va),eval_tiles=len(val),manifest=SPLIT,torch=TORCH,code=version,
                pretraining=Y_SHA if is_y else PRETRAIN_SHA,protocol=FORMAT,
                ultralytics=Y_VERSION if is_y else None,parameter_count=sum(p.numel() for p in model.parameters()))
    publish(out/'config.json',config)
    last=out/'last.pt'
    step=0
    if last.exists():
        step=restore(last,model,opt,config,'cuda')
    elif seed==42 and mode in ORIGINAL:
        folder,old,_=legacy(mode,version)
        step=restore(folder/'last.pt',model,opt,old,'cuda')
        require(step==STEPS,'wrong old checkpoint')
    total=epoch*STEPS
    require(step<=total,'checkpoint beyond requested endpoint')
    print('TRAIN',mode,seed,'resume',step,'target',total,flush=True)
    training(model)
    start=step
    t=time.monotonic()
    first=step//STEPS
    for e in range(first,epoch):
        order=ds.order(seed+e)
        require(len(order)==STEPS*16,'order length')
        skip=(step-e*STEPS)*16
        loader=make_loader(ds,order[skip:],2,pack=16)
        for block in loader:
            factor=min(1.,(step+1)/250)
            for g,lr in zip(opt.param_groups,(2e-5,2e-4)):g['lr']=lr*factor
            opt.zero_grad(set_to_none=True)
            a.current=guard.choose(step)
            acc=16//a.current
            begin=time.monotonic()
            avg=sum(optimize(model,opt,fn,piece,'cuda',guard,acc) for piece in split_cpu(block,a.current))/acc
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            guard.before()
            guard.controller.record(time.monotonic()-begin)
            step+=1
            if step%25==0 or step==start+1 or step%STEPS==0:
                print('UPDATE',json.dumps(dict(step=step,batch=a.current,accumulation=acc,loss=avg,
                      grad=float(norm),seconds_per_update=(time.monotonic()-t)/(step-start),
                      peak_MiB=int(torch.cuda.max_memory_reserved()/2**20))),flush=True)
            if step%50==0 or step%STEPS==0:
                save(last,model,opt,config,step,'cuda')
        require(step==(e+1)*STEPS,'incomplete epoch')
    require(step==total,'incomplete training')
    opt.zero_grad(set_to_none=True)
    del opt,fn
    torch.cuda.empty_cache()
    a.current=2
    guard.controller.ceiling=guard.controller.current=2
    guard.budget(2)
    dest=out/f'e{epoch}'
    dest.mkdir(exist_ok=True)
    metrics=evaluate(model,val,'cuda',guard,dest)
    row=pack(dict(config,total=total),metrics)
    check(row,mode,seed,epoch,version)
    publish(dest/'done.json',row)
    print('ENDPOINT',mode,epoch,metrics,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=MODES)
    p.add_argument('seed',type=int,choices=(41,42,43))
    p.add_argument('epoch',type=int,choices=EPOCHS)
    p.add_argument('cap',type=int,choices=(2,4,8))
    args=p.parse_args()
    try:run(args)
    except (Pause,torch.cuda.OutOfMemoryError) as exc:
        print('RESOURCE_PAUSE',exc,flush=True)
        if isinstance(exc,Pause):sys.exit(75)
        sys.exit(80+args.current//2 if args.current>2 else 76)
