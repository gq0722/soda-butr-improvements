"""Real-data entry. The production queue uses only verified Images.zip and pinned weights."""
import argparse, json, os, sys, time, random, hashlib, math, zipfile
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .model import Detector, MODES, PRETRAIN_SHA
from .base import criterion
from .data import Tiles, collate, manifests, digest, PROTOCOL, IMAGE_HASH
from .guard import Guard, Pause, WORK, ROOT, REPO
from .evaluate import evaluate
from .adaptive import EFFECTIVE, pair_view, split_cpu

PRE=Path(os.environ.get('SODA_WEIGHTS',ROOT/'butr_s_visdrone.pth')).resolve()
LABELS=REPO/'labels.zip'
IMAGES=Path(os.environ.get('SODA_IMAGES',ROOT/'Images.zip')).resolve()


def write_json(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    os.replace(tmp,p)


def stamp(p):
    st=p.stat()
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]


def restore(path,model,opt,config,dev):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if config!=state['config']:raise ValueError('checkpoint protocol mismatch')
    model.load_state_dict(state['model'],strict=True)
    opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['cpu'])
    if dev=='cuda':torch.cuda.set_rng_state(state['cuda'])
    return state['step']


def save(path,model,opt,config,step,dev):
    tmp=path.with_suffix('.tmp')
    torch.save(dict(config=config,step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                    cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if dev=='cuda' else None),tmp)
    os.replace(tmp,path)


def make_loader(ds,order,workers,pack=2):
    # A separate generator prevents loader creation from shifting the detector RNG on resume.
    return DataLoader(ds,batch_size=pack,sampler=order,num_workers=workers,collate_fn=collate,
                      generator=torch.Generator().manual_seed(41),
                      **({'prefetch_factor':1} if workers else {}))


def optimize(model,opt,lossfn,batch,device,guard,acc):
    x,flags,targets,_=batch
    guard.before()
    x=x.to(device).float().div_(255)
    targets=[{k:v.to(device) for k,v in t.items()} for t in targets]
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
        pred,aux,_=model(x,flags.to(device),targets)
        # Normalize per original adjacent pair even when more examples share a forward.
        n=len(targets)
        if n not in (2,4,8):raise ValueError('unexpected microbatch')
        detection=sum(sum(lossfn(pair_view(pred,i,n),targets[i:i+2]).values())
                      for i in range(0,n,2))/(n//2)
        loss=detection+.1*aux.get('scale',0)+.05*aux.get('edge',0)
    if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
    (loss/acc).backward()
    value=float(loss.detach())
    guard.after()
    return value


def gate_examples(ds):
    # Always exercise true positives, a clipped instance, and a negative tile.
    a=b=c=None
    for i in range(len(ds)):
        _,_,t,_=ds[i]
        if not len(t['boxes']):c=i
        elif (t['visible']==0).any():a=i
        else:b=i
        if None not in (a,b,c):return [a,b,a,c,c,c]
    raise ValueError('No complete, partial and empty examples available')


def run(a):
    live=a.stage!='local'
    a.current_micro=2
    dynamic=live and a.stage!='preflight'
    effective=EFFECTIVE if live else 2
    guard=Guard(live,a.max_batch if dynamic else 2)
    dev='cuda' if live else a.device
    if live:
        if a.seed!=42:raise ValueError('This worker is reserved for training seed 42')
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA BF16 required')
        guard.budget(2)
        proof=json.loads((WORK/'verified.json').read_text())
        if proof['stamp']!=stamp(IMAGES) or proof['sha256']!=IMAGE_HASH:raise ValueError('image archive changed')
        imgs,labels=IMAGES,LABELS
        out=WORK/'runs'/f'{a.stage}_{a.mode}_s{a.seed}'
    else:
        imgs,labels=a.pilot,LABELS
        out=a.out
        if not imgs or not out:raise ValueError('local needs --pilot and --out')
        if digest(imgs)!='108b34fc18d9d7b6d92b04f2686ebc2d9f7cf96c016e5f301f4d828bd494c16f':
            raise ValueError('wrong engineering subset')
    torch.set_num_threads(1 if live else 3)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    sizes,ids=manifests(labels)
    gate=a.stage in ('local','preflight')
    if gate:
        with zipfile.ZipFile(imgs) as z:available=set(z.namelist())
        tr=[i for i in ids['quick20'] if i+'.jpg' in available][:8]
        va=[i for i in ids['fastdev'] if i+'.jpg' in available][:4]
        if len(tr)!=8 or len(va)!=4:raise ValueError('insufficient images for gate')
    else:
        tk,vk=PROTOCOL[a.stage]
        tr,va=ids[tk],ids[vk]
    train=Tiles(imgs,labels,sizes,tr)
    val=Tiles(imgs,labels,sizes,va)
    out.mkdir(parents=True,exist_ok=True)
    updates=math.ceil(len(train)/effective)
    acc=1 if not live else 8
    total=3 if gate else updates*(1 if a.stage=='screen' else 3)
    config=dict(mode=a.mode,stage=a.stage,seed=a.seed,train=len(tr),validation=len(va),tiles=len(train),
                eval_tiles=len(val),total=total,batch='auto' if dynamic else 2,
                effective=effective,accumulation='auto' if dynamic else acc,device=dev,torch=str(torch.__version__),
                pretraining=PRETRAIN_SHA if live else None,engineering_only=gate,
                manifest=hashlib.sha256(json.dumps([tr,va]).encode()).hexdigest(),
                code=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest())
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=config:
        raise ValueError('run configuration changed; use a new run')
    write_json(out/'config.json',config)
    print('CONFIG',json.dumps(config),flush=True)
    model=Detector(a.mode,PRE if live else None).to(dev)
    lossfn=criterion().to(dev)
    opt=torch.optim.AdamW([dict(params=model.backbone.parameters(),lr=2e-5),
                           dict(params=[p for k,p in model.named_parameters() if not k.startswith('backbone.')],lr=2e-4)],
                          weight_decay=.000065,foreach=False)
    path=out/'last.pt'
    step=restore(path,model,opt,config,dev) if path.exists() else 0
    print('resume',step,flush=True)
    if step>total:raise ValueError('checkpoint beyond plan')
    t0=time.monotonic()
    start=step
    model.train()
    for m in model.modules():
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.eval()
    if gate:
        examples=gate_examples(train)
        # Include one full accumulated optimizer step plus a reload on the server.
        if live:
            examples=examples[:2]*8+examples[2:4]*8+examples[4:]*8
    for epoch in range(step//updates if not gate else 0, math.ceil(total/updates) if not gate else 1):
        if step>=total:break
        order=examples if gate else train.order(a.seed+epoch)
        offset=(step if gate else step%updates)*effective
        batches=iter(make_loader(train,order[offset:],0 if gate else 2,pack=effective))
        stop=total if gate else min(total,(epoch+1)*updates)
        while step<stop:
            # Identical warm-up and LR trajectory within each stage, no metric-driven picking.
            factor=min(1.,(step+1)/250) if not gate else 1.
            for g,lr in zip(opt.param_groups,[2e-5,2e-4]):g['lr']=lr*factor
            opt.zero_grad(set_to_none=True)
            block=next(batches)
            micro=guard.choose(step) if dynamic else 2
            a.current_micro=micro
            acc=effective//micro
            pieces=split_cpu(block,micro) if live else [block]
            begin=time.monotonic()
            avg=sum(optimize(model,opt,lossfn,piece,dev,guard,acc) for piece in pieces)/acc
            if gate and model.edge is not None and step<2:
                param=model.edge.beta if step==0 else model.edge.project.weight
                if param.grad is None or not param.grad.abs().sum()>0:raise ValueError('silent H11 edge branch')
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if live:guard.before()
            if dynamic:guard.controller.record(time.monotonic()-begin)
            step+=1
            if gate or step%10==0 or step==start+1 or step==total:
                entry=dict(step=step,batch=micro,accumulation=acc,probe_util=guard.util,
                           delay=guard.delay,loss=avg,norm=float(norm),seconds_per_update=(time.monotonic()-t0)/(step-start),
                           peak_reserved_MiB=int(torch.cuda.max_memory_reserved()/2**20) if dev=='cuda' else None)
                print('UPDATE',json.dumps(entry),flush=True)
            if gate or step%50==0 or step==stop:
                guard.before()
                save(path,model,opt,config,step,dev)
                if gate and step==1:
                    if restore(path,model,opt,config,dev)!=step:raise ValueError('reload')
        del batches
    if step!=total:raise ValueError('incomplete training')
    opt.zero_grad(set_to_none=True)
    del opt,lossfn
    if dev=='cuda':torch.cuda.empty_cache()
    a.current_micro=2
    if live:
        guard.controller.current=guard.controller.ceiling=2
        guard.budget(2)
    report=evaluate(model,val,dev,guard,out)
    if gate:
        report=dict(engineering_only=True,eval_images=report['images'],eval_tiles=report['tiles'],reload=True)
    write_json(out/'done.json',dict(config=config,step=step,result=report))
    print('FINISHED',a.mode,step,report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['local','preflight',*PROTOCOL],required=True)
    p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--pilot',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--max-batch',type=int,choices=(2,4,8),default=8)
    args=p.parse_args()
    try:run(args)
    except (Pause,torch.cuda.OutOfMemoryError) as exc:
        print('RESOURCE_PAUSE',exc,flush=True)
        if isinstance(exc,Pause):sys.exit(75)
        b=getattr(args,'current_micro',2)
        sys.exit(80+b//2 if b>2 else 76)
