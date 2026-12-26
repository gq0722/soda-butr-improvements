"""Automatic P0 through P5, with a durable stage boundary before any training."""
import argparse
import os
import subprocess
import sys
import time
import zipfile
from . import stats, protocol as p, report
import torch
from soda_formal.adaptive import admissible,START_FREE
from soda_formal.data import IMAGE_HASH,digest,require
from soda_formal.guard import WORK,GPU,Pause,sample
from soda_formal.model import PRETRAIN_SHA
from soda_formal.train import IMAGES,PRE,stamp,write_json
from .models import BASE,DYNAMIC
from .worker import checkpoint

STATE = p.ROOT/'state.json'
CHECKS = [('G1Q300','G1'),('G1Q300','Q300'),('G1Q300','G0'),('G1Edge','G1'),
          ('G1Rank','G1'),('G1Rank','G2'),('BUTRG1','BUTR')]


class PauseRun(Exception):
    pass


def stop():
    if (WORK/'STOP').exists() or (p.ROOT/'DRAIN').exists():
        raise PauseRun()


def status(phase,**kw):
    print(phase,kw,flush=True)
    write_json(p.ROOT/'status.json',dict(phase=phase,updated=time.time(),**kw))


def initial(v):
    return dict(version=v,phase='START',sources=['8269706','123a09e'],models={},comparisons={},
                references={m:p.history(m) for m in p.HISTORY},diagnostics={},issues=[])


def record(s,phase,push):
    s['phase'] = phase
    write_json(STATE,s)
    pending = not report.publish(s,push)
    status(phase,completed=len(s['models']),comparisons=len(s['comparisons']),
           synced=not pending if push else None)
    return not pending


def verify_inputs():
    require(str(torch.__version__)==p.prev.TORCH,'use original torch '+p.prev.TORCH)
    subprocess.run(['nvidia-smi','-i',GPU,'--query-gpu=name','--format=csv'],check=True)
    p.prev.data()
    require(digest(PRE)==PRETRAIN_SHA,'incorrect VisDrone file')
    proof = dict(stamp=stamp(IMAGES),sha256=IMAGE_HASH)
    require(proof['stamp'][2]==26754343886 and digest(IMAGES)==IMAGE_HASH,'bad Images.zip')
    if not (WORK/'verified.json').exists() or p.prev.read(WORK/'verified.json')!=proof:
        with zipfile.ZipFile(IMAGES) as z:
            require(len(z.namelist())==24828 and z.testzip() is None,'archive error')
    require(proof['stamp']==stamp(IMAGES),'archive changed')
    write_json(p.ROOT/'verified.json',proof)


def ready(tag):
    recent = []
    while True:
        stop()
        try:
            free,util,_,peer = sample()
            recent = (recent+[(free,util,peer)])[-6:] if free>=START_FREE else []
            if admissible(recent):
                return
            status('WAIT_RESOURCES',run=tag,free=free,util=util)
        except Pause as exc:
            recent.clear()
            status('WAIT_RESOURCES',run=tag,reason=str(exc))
        time.sleep(5 if recent else 30)


class Schedule:
    def __init__(self,s,push):
        self.s,self.push,self.v = s,push,s['version']
        self.verified = False
        self.cache = {}

    def gpu(self,seed,m,e,replay=False):
        if not self.verified:
            status('VERIFY_INPUT')
            verify_inputs()
            self.verified = True
        cap = 2 if replay or m in DYNAMIC else 8
        tag = f'{seed}-{m}-e{e}'
        folder = p.folder(seed,m)
        folder.mkdir(parents=True,exist_ok=True)
        while True:
            stop()
            require(p.version()==self.v,'implementation changed')
            ready(tag)
            cmd = [sys.executable,'-B','-u','-m','follow30.worker',m,str(seed),str(e),str(cap)]
            if replay:
                cmd.append('--replay')
            with (folder/'train.log').open('a') as log:
                child = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
                status('REPLAY' if replay else 'TRAIN',run=tag,pid=child.pid,cap=cap)
                rc = child.wait()
            if not rc:
                return
            stop()
            if rc==75:
                status('YIELD',run=tag)
                time.sleep(90)
            elif rc in (82,84) and rc-80<cap:
                cap = rc-80
                status('OOM_BACKOFF',run=tag,cap=cap)
                time.sleep(30)
            else:
                raise RuntimeError(f'{tag} failed {rc}, check {folder}/train.log')

    def bootstrap(self,seed,m):
        stop()
        if (seed,m) in self.cache:
            return self.cache[seed,m]
        folder = p.folder(seed,m)
        folder.mkdir(parents=True,exist_ok=True)
        if not stats.path(seed,m).exists():
            for attempt in range(2):
                status('BOOTSTRAP',seed=seed,model=m)
                with (folder/'bootstrap.log').open('a') as log:
                    rc = subprocess.run([sys.executable,'-B','-u','-m','follow30.stats',str(seed),m],
                              stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='')).returncode
                if not rc:
                    break
                if rc==85 and attempt==0:
                    self.gpu(seed,m,5,replay=True)
                else:
                    raise RuntimeError(f'bootstrap failed for {m} s{seed}, see {folder}/bootstrap.log')
        obj = stats.load(seed,m,self.v)
        self.cache[seed,m] = obj
        self.s['diagnostics'][f'{seed}-{m}'] = obj['diagnostic']
        return obj

    def compare(self,stage,seed,coeffs,label):
        key = f'{stage}-{seed}-{label}'
        if key in self.s['comparisons']:
            return
        cache = {m:self.bootstrap(seed,m) for m in coeffs}
        result = stats.contrast(cache,coeffs)
        self.s['comparisons'][key] = dict(stage=stage,seed=seed,label=label,**result)

    def pair(self,stage,seed,a,b):
        self.compare(stage,seed,{a:1,b:-1},a+' − '+b)

    def p0(self):
        # Resume in the same data directory, even if some historical rolling weights advanced.
        for m in dict.fromkeys(['G2','G1']+list(p.HISTORY)):
            self.bootstrap(42,m)
        check = stats.contrast({m:self.cache[42,m] for m in ('G2','G1')},{'G2':1,'G1':-1})
        original = p.prev.read(p.prev.result(42,5,'paired_G2_G1'))
        for field in p.FIELDS:
            d,ref = check[field],original[field]
            require(d['valid']==ref['valid'] and abs(d['delta']-ref['delta'])<.001 and
                    max(abs(a-b) for a,b in zip(d['interval95'],ref['interval95']))<.001,
                    'reference interval replay mismatch')
        for a,b in p.REQUIRED:
            self.pair('P0-original',42,a,b)
        for a,b in p.EXTRA:
            self.pair('P0-extra',42,a,b)
        require(sum(k.startswith('P0-') for k in self.s['comparisons'])==13,'incomplete P0')
        self.s['p0_verified'] = True
        record(self.s,'P0_COMPLETE',self.push)

    def endpoint(self,stage,seed,m,e):
        stop()
        tag = f'{seed}-{m}-e{e}'
        dest = p.folder(seed,m)/f'e{e}/done.json'
        if not dest.exists():
            require(tag not in self.s['models'],'summary exists but local run missing')
            self.gpu(seed,m,e)
        row = p.validate(p.prev.read(dest),m,seed,e,self.v)
        require(checkpoint(seed,m,e).is_file(),'missing snapshot '+tag)
        if tag in self.s['models']:
            require(self.s['models'][tag]==row,'changed result '+tag)
            return
        self.s['models'][tag] = row
        record(self.s,stage+'_'+tag,self.push)

    def arm(self,stage,seed,m):
        for e in range(1,6):
            self.endpoint(stage,seed,m,e)
        if seed==42:
            for a,b in CHECKS:
                if a==m:
                    self.pair(stage,seed,a,b)
            if stage=='P1':
                self.compare(stage,42,dict(G1Q300=1,G1=-1,Q300=-1,G0=1),'交互效应')
        elif m in BASE:
            self.pair(stage,seed,m,BASE[m])
        record(self.s,f'{stage}_{seed}_{m}_COMPLETE',self.push)

    def run(self):
        s = self.s
        stop()
        if not s.get('p0_verified'):
            self.p0()
        require(s.get('p0_verified') and sum(k.startswith('P0-') for k in s['comparisons'])==13,
                'finish P0 before training')
        s['issues'] = []
        for stage,seed,m in p.stages(None):
            try:
                self.arm(stage,seed,m)
            except PauseRun:
                raise
            except Exception as exc:
                if not self.verified:
                    raise
                print('ARM_ERROR',stage,m,repr(exc),flush=True)
                s['issues'].append(stage+'-'+m)
                record(s,'ARM_ERROR',self.push)
        require(not s['issues'],'incomplete candidate cohort, no selection')
        current = dict(s['references'])
        current.update({m:s['models'][f'42-{m}-e5'] for m in BASE})
        chosen = p.select(current)
        require(s.setdefault('selection',chosen)==chosen,'frozen selection changed')
        record(s,'P5_SELECTED',self.push)
        for stage,seed,m in p.stages(chosen):
            if stage=='P5':
                self.arm(stage,seed,m)
        require(len(s['models'])==40 and len(s['comparisons'])==23,'incomplete final cohort')
        if not record(s,'DONE',self.push):
            status('SYNC_PENDING',completed=40)
            raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--push',action='store_true')
    parser.add_argument('--sync-only',action='store_true')
    a = parser.parse_args()
    v = p.version()
    if a.plan:
        print('P0',len(p.REQUIRED),'+',len(p.EXTRA),'pairs',len(p.HISTORY),'reference models')
        for stage,seed,m in p.stages(None):
            print(stage,seed,m,'e1-e5 vs',BASE[m])
        print('P5 selected candidate and parent x seeds',p.SEEDS,'e1-e5')
        print('40 epochs',40*p.prev.STEPS,'updates',v)
        return
    import fcntl
    p.ROOT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True)
    if a.push or a.sync_only:
        report.validate()
    with (WORK/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not STATE.exists():
            require(not a.sync_only and not (p.OUT/'summary.json').exists(),'restore original SODA_HOME')
            s = initial(v)
            record(s,'START',a.push)
        else:
            s = p.prev.read(STATE)
            require(s['version']==v and s['references']==initial(v)['references'],'wrong version or references')
        if a.sync_only or s['phase']=='DONE':
            require(record(s,s['phase'],a.push or a.sync_only),'push not confirmed')
            return
        try:
            Schedule(s,a.push).run()
        except PauseRun:
            record(s,'PAUSED',a.push)
        except Exception as exc:
            print('BLOCKED',repr(exc),flush=True)
            record(s,'BLOCKED',a.push)
            raise


if __name__=='__main__':
    main()
