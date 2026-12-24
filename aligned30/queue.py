"""Single-card scheduler. The parent never creates a CUDA context."""
import argparse
import fcntl
import os
import subprocess
import sys
import time
import zipfile

import torch
from soda_formal.assets import fetch
from soda_formal.data import require,digest,IMAGE_HASH
from soda_formal.guard import WORK,GPU,Pause,sample,reserve
from soda_formal.adaptive import admissible,START_FREE
from soda_formal.train import IMAGES,PRE,stamp,write_json
from soda_formal.model import PRETRAIN_SHA
from .models import YOLO,Y_SHA,Y_URL,Y_VERSION,MODES
from .protocol import (ROOT,TORCH,MILESTONES,ORIGINAL,PLANS,code,data,legacy,read,check,
                       directory,result,publish)
from .worker import Y_PATH
from .report import render


def status(state,**kwargs):
    obj=dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),state=state,**kwargs)
    print(obj,flush=True)
    write_json(ROOT/'status.json',obj)


def halt():
    if (WORK/'STOP').exists():
        status('STOPPED')
        raise SystemExit(0)


def prepare(modes):
    data()
    require(str(torch.__version__)==TORCH,'use the original environment '+TORCH)
    subprocess.run(['nvidia-smi','-i',GPU,'--query-gpu=name','--format=csv'],check=True)
    if any(m in YOLO for m in modes):
        import importlib.metadata
        require(importlib.metadata.version('ultralytics')==Y_VERSION,'install ultralytics=='+Y_VERSION)
        fetch(Y_PATH,Y_URL,Y_SHA,None,halt)
        require(digest(Y_PATH)==Y_SHA,'wrong yolo11s.pt')
    if any(m not in YOLO for m in modes):
        require(digest(PRE)==PRETRAIN_SHA,'wrong VisDrone weights')
    status('VERIFY_INPUT')
    proof=dict(stamp=stamp(IMAGES),sha256=IMAGE_HASH)
    require(proof['stamp'][2]==26754343886,'archive size')
    previous=WORK/'verified.json'
    require(digest(IMAGES)==IMAGE_HASH,'Images.zip hash')
    if not previous.exists() or read(previous)!=proof:
        with zipfile.ZipFile(IMAGES) as z:
            require(len(z.namelist())==24828 and z.testzip() is None,'archive integrity')
    require(proof['stamp']==stamp(IMAGES),'archive changed')
    write_json(ROOT/'verified.json',proof)


def ready(tag):
    samples=[]
    while True:
        halt()
        try:
            f,u,_,p=sample()
            samples=(samples+[(f,u,p)])[-6:] if f>=START_FREE else []
            if admissible(samples):return
            status('WAIT_RESOURCES',run=tag,free=f,util=u,stable_samples=len(samples))
            time.sleep(5 if samples else 30)
        except Pause as exc:
            status('YIELD',run=tag,reason=str(exc))
            samples.clear()
            time.sleep(30)


def endpoint(mode,seed,epoch,v):
    tag=f'{mode}-s{seed}-e{epoch}'
    out=directory(seed,mode)
    dest=result(seed,epoch,mode)
    if seed==42 and mode in ORIGINAL and epoch==1:
        _,_,row=legacy(mode,v)
        # The original four summaries are already in Git.
        if mode=='G3m':publish(dest,row)
        status('REUSED',run=tag)
        return
    path=out/f'e{epoch}'/'done.json'
    out.mkdir(parents=True,exist_ok=True)
    ceiling=2 if mode in YOLO or mode=='BUTR' else 8
    while not path.exists():
        halt()
        if dest.is_file():
            check(read(dest),mode,seed,epoch,v)
            raise RuntimeError(f'{tag} is published but missing locally. Restore the original SODA_HOME before extending.')
        ready(tag)
        require(code()==v,'code changed during run')
        cmd=[sys.executable,'-B','-u','-m','aligned30.worker',mode,str(seed),str(epoch),str(ceiling)]
        with (out/'train.log').open('a') as log:
            p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            status('TRAIN',run=tag,pid=p.pid,cap=ceiling)
            rc=p.wait()
        halt()
        if rc==75:
            status('YIELD',run=tag)
            time.sleep(120)
        elif rc in (82,84) and rc-80<ceiling:
            ceiling=rc-80
            status('OOM_BACKOFF',run=tag,cap=ceiling)
            time.sleep(60)
        elif rc or not path.is_file():raise RuntimeError(f'{tag} failed, rc={rc}, see {out}/train.log')
    publish(dest,check(read(path),mode,seed,epoch,v))
    status('COMPLETE',run=tag)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('plan',choices=tuple(PLANS)+('custom',))
    parser.add_argument('--modes',nargs='+',choices=MODES)
    parser.add_argument('--seed',choices=(41,42,43),type=int,default=42)
    parser.add_argument('--through',type=int,choices=MILESTONES)
    a=parser.parse_args()
    if bool(a.modes)!=(a.plan=='custom'):parser.error('use --modes with custom only')
    modes=a.modes or PLANS[a.plan]
    end=a.through or (3 if a.plan=='curves' else 1)
    ROOT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'queue.lock').open('a') as lock:
        print('Waiting for the screen30/G3m worker lock',flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            halt()
            v=code()
            prepare(modes)
            if a.seed==42 and (WORK/'runs/screen_G3m_s42/done.json').exists():
                endpoint('G3m',42,1,v)
                render(42,1,v)
            for epoch in MILESTONES:
                if epoch>end:break
                for mode in modes:
                    endpoint(mode,a.seed,epoch,v)
                    render(a.seed,epoch,v)
            status('DONE_REVIEW',plan=a.plan,seed=a.seed,through=end)
        except Exception as e:
            status('BLOCKED',reason=str(e))
            raise


if __name__=='__main__':main()
