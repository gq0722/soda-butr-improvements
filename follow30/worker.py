"""One isolated training/evaluation subprocess. Mirrors aligned30.worker's optimizer schedule."""
import argparse
import json
import random
import sys
import time
import torch

from aligned30 import protocol as old
from aligned30.models import training
from aligned30.checkpoints import snapshot
from soda_formal.adaptive import split_cpu
from soda_formal.data import Tiles,IMAGE_HASH,require
from soda_formal.evaluate import evaluate
from soda_formal.guard import Guard,Pause
from soda_formal.train import IMAGES,PRE,stamp,save,restore,make_loader,optimize,write_json
from . import protocol as p
from .models import DYNAMIC,build,model_for

STEPS = old.STEPS


def checkpoint(seed,mode,epoch):
    return p.folder(seed,mode)/'weights'/f'epoch-{epoch:02d}.pt'


def reload_for_eval(seed,mode,row):
    ref = {k:v for k,v in row['config'].items() if k!='total'}
    if p.historical(seed,mode):
        root = old.directory(seed,mode)
        files = [root/'checkpoints-v2/epoch-05.pt',root/'checkpoints-v2/last.pt',root/'last.pt']
    else:
        files = [checkpoint(seed,mode,5),p.folder(seed,mode)/'weights/last.pt']
    for f in files:
        if not f.is_file():
            continue
        try:
            state = torch.load(f,map_location='cpu',weights_only=True)
            if state['step']!=5*STEPS or state['config']!=ref:
                continue
            model = model_for(mode,PRE)
            model.load_state_dict(state['model'],strict=True)
            print('REPLAY_ONLY',mode,f.name,flush=True)
            return model
        except (OSError,RuntimeError,EOFError,KeyError,ValueError) as exc:
            print('REJECT_WEIGHT',f.name,type(exc).__name__,flush=True)
    raise FileNotFoundError('No matching epoch-5 checkpoint for '+mode)


def train(a,v,ds,guard):
    mode,seed,epoch = a.mode,a.seed,a.epoch
    out = p.folder(seed,mode)
    model,fn,opt = build(mode,PRE,'cuda')
    cfg = p.config(mode,seed,v,sum(q.numel() for q in model.parameters()))
    last = out/'weights/last.pt'
    old.publish(last.parent/'config.json',cfg)
    step = 0
    start = last if last.exists() else max(last.parent.glob('epoch-*.pt'),default=None)
    if start is not None:
        step = restore(start,model,opt,cfg,'cuda')
    total = epoch*STEPS
    require(total-STEPS<=step<=total,'step outside requested epoch')
    if step==total:
        snapshot(start,epoch)
    training(model)
    initial = step
    print('TRAIN',mode,seed,'resume',step,'target',total,flush=True)
    order = ds.order(seed+epoch-1)
    require(len(order)==STEPS*16,'order length')
    skip = (step-(epoch-1)*STEPS)*16
    t = time.monotonic()
    for block in make_loader(ds,order[skip:],2,pack=16):
        factor = min(1.,(step+1)/250)
        for g,lr in zip(opt.param_groups,(2e-5,2e-4)):
            g['lr'] = lr*factor
        if mode=='G1Rank':
            model.strength = .65*min(1.,step/1000)
        opt.zero_grad(set_to_none=True)
        a.current = guard.choose(step)
        acc = 16//a.current
        begin = time.monotonic()
        avg = sum(optimize(model,opt,fn,piece,'cuda',guard,acc)
                  for piece in split_cpu(block,a.current))/acc
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        guard.before()
        guard.controller.record(time.monotonic()-begin)
        step += 1
        if step%25==0 or step in (initial+1,total):
            print('UPDATE',json.dumps(dict(step=step,batch=a.current,accumulation=acc,loss=avg,
                grad=float(norm),seconds_per_update=(time.monotonic()-t)/(step-initial),
                peak_MiB=int(torch.cuda.max_memory_reserved()/2**20))),flush=True)
        if step%50==0 or step==total:
            save(last,model,opt,cfg,step,'cuda')
            if step==total:
                snapshot(last,epoch)
    require(step==total and checkpoint(seed,mode,epoch).is_file(),'incomplete epoch')
    opt.zero_grad(set_to_none=True)
    return model,dict(cfg,total=step)


def run(a):
    a.current = 2
    mode,seed,epoch = a.mode,a.seed,a.epoch
    v = p.version()
    require(str(torch.__version__)==old.TORCH and torch.cuda.is_bf16_supported(),'original BF16 environment required')
    require(old.read(p.ROOT/'verified.json')==dict(stamp=stamp(IMAGES),sha256=IMAGE_HASH),'dataset changed')
    cap = 2 if a.replay or mode in DYNAMIC else a.cap
    guard = Guard(True,cap)
    guard.budget(2)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    sizes,tr,va = old.data()
    val = Tiles(IMAGES,old.LABELS,sizes,va)
    require(len(val)==11136,'validation size')
    out = p.folder(seed,mode)
    if a.replay:
        require(epoch==5,'replay only at e5')
        row = p.reference(seed,mode,v)
        model = reload_for_eval(seed,mode,row).to('cuda')
        dest = out/'replay'
    else:
        require(not p.historical(seed,mode),'refuse to retrain history')
        ds = Tiles(IMAGES,old.LABELS,sizes,tr)
        require(len(ds)==72760,'training size')
        model,cfg = train(a,v,ds,guard)
        dest = out/f'e{epoch}'
    torch.cuda.empty_cache()
    a.current = 2
    guard.controller.ceiling = guard.controller.current = 2
    guard.budget(2)
    dest.mkdir(parents=True,exist_ok=True)
    metrics = evaluate(model,val,'cuda',guard,dest)
    if a.replay:
        require(all(abs(metrics[k]-row['metrics'][k])<.001 for k in old.METRICS),
                're-evaluation does not reproduce saved scores')
        old.publish(dest/'verified.json',row)
    else:
        row = p.validate(old.pack(cfg,metrics),mode,seed,epoch,v)
        old.publish(dest/'done.json',row)
    print('ENDPOINT',mode,seed,epoch,metrics,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=sorted(set(p.HISTORY)|set(p.BASE)))
    parser.add_argument('seed',type=int,choices=(41,42,43))
    parser.add_argument('epoch',type=int,choices=old.EPOCHS)
    parser.add_argument('cap',type=int,choices=(2,4,8))
    parser.add_argument('--replay',action='store_true')
    args = parser.parse_args()
    try:
        run(args)
    except (Pause,torch.cuda.OutOfMemoryError) as exc:
        print('RESOURCE_PAUSE',exc,flush=True)
        if isinstance(exc,Pause):
            sys.exit(75)
        sys.exit(80+args.current//2 if args.current>2 else 76)
