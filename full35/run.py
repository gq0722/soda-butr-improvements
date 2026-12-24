"""35 hours from launch, including downloads. Resume never resets the deadline."""
import argparse
import gc
import hashlib
import json
import os
import shutil
import signal
import time
from contextlib import closing

import torch

from soda_formal.assets import prepare
from soda_formal.data import IMAGE_HASH, digest, require
from soda_formal.guard import ROOT, REPO, WORK
from soda_formal.model import PRETRAIN_SHA
from soda_formal.train import IMAGES, PRE, LABELS, write_json
from . import report
from .budget import cadence, lr_scale, more, reserve_seconds
from .data import EFFECTIVE, count, index_data, plan, prefetched, stream, train_steps
from .engine import Runner, calibrate, load_ema, predictions, replay
from .model import ARMS

RUN = ROOT/'full35-seed42'
STATE = RUN/'state.json'
LIMIT = 35*3600


class End(Exception):
    pass


class EvaluateNow(Exception):
    pass


def version():
    sources = [REPO/'cross_tile_geometry.py', REPO/'aligned30/models.py']
    for folder in ('src','soda_formal','full35'):
        sources.extend(sorted((REPO/folder).rglob('*.py')))
    h = hashlib.sha256()
    for path in sources:
        h.update(path.relative_to(REPO).as_posix().encode())
        h.update(path.read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def state():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding='utf8'))
    t = min(time.time(),float(os.getenv('FULL35_LAUNCH',time.time())))
    return dict(version=version(),started=t,deadline=t+LIMIT,phase='START',completed=0,
                runs=[],events=[],scores={},plan={},torch=str(torch.__version__))


def left(s):
    return s['deadline']-time.time()


def check(s):
    if (RUN/'STOP').exists():
        raise End('STOPPED')
    if left(s)<210:
        raise End('TIME_LIMIT')


def log(s,phase,push=False,share=False):
    s.update(phase=phase)
    write_json(STATE,s)
    print(phase,'remaining_hours',round(left(s)/3600,3),flush=True)
    if share:
        can_push = push and left(s)>190
        published = report.publish(s,can_push)
        s['synced'] = (can_push and published) if push else None
        write_json(STATE,s)


def key(s,arm,e):
    return dict(version=s['version'],arm=arm,seed=42,epoch=e,torch=s['torch'],
                schedule=[s['plan'][str(i)] for i in range(1,e+1)])


def checkpoint(s,arm,e):
    m = s['plan'][str(e)]['micro']
    return RUN/f'{arm}-e{e:03}-b{m}.pt'


def train_one(s,arm,epoch,data,tr,workers):
    spec = s['plan'][str(epoch)]
    micro = spec['micro']
    epoch_key = key(s,arm,epoch)
    path = checkpoint(s,arm,epoch)
    progress = path.with_suffix('.progress.json')
    final = path.with_suffix('.done.json')
    steps = train_steps(epoch)
    blocks = plan(data,tr,epoch)
    require(count(blocks)==steps*EFFECTIVE,'unmatched epoch size')
    if final.exists():
        row = json.loads(final.read_text())
        require(path.is_file() and row['micro']==micro and row['epoch']==epoch and row['arm']==arm,'inconsistent result')
        return row
    if shutil.disk_usage(RUN).free < 7*2**30:
        if epoch>1:
            raise EvaluateNow()
        raise End('DISK_LOW')
    check(s)
    torch.cuda.reset_peak_memory_stats()
    runner = Runner(arm,PRE)
    elapsed = 0.
    skip = 0
    if path.exists():
        skip = runner.restore(path,epoch_key)
        if progress.exists():
            p = json.loads(progress.read_text())
            elapsed = p['elapsed']
    elif epoch>1:
        old = runner.restore(checkpoint(s,arm,epoch-1),key(s,arm,epoch-1))
        require(old==train_steps(epoch-1),'previous epoch incomplete')
    require(runner.step==sum(train_steps(i) for i in range(1,epoch))+skip and
            0<=skip<=steps,'mismatched update count')
    print('TRAIN',arm,epoch,skip,steps,spec,flush=True)
    start = time.monotonic()
    done = skip
    def save():
        runner.checkpoint(path,epoch_key,done)
        write_json(progress,dict(within=done,elapsed=elapsed+time.monotonic()-start))
    with closing(prefetched(stream(data,IMAGES,blocks,epoch,EFFECTIVE,workers,skip*EFFECTIVE))) as source:
        for batch in source:
            if left(s)<240 or (RUN/'STOP').exists():
                save()
                raise End('STOPPED' if (RUN/'STOP').exists() else 'TIME_LIMIT')
            if epoch>1 and left(s)<s['reserve']:
                save()
                raise EvaluateNow()
            loss,norm = runner.update(batch,micro,spec['lr_factor'])
            done += 1
            if done==skip+1 or done%100==0 or done==steps:
                sec = (time.monotonic()-start)/(done-skip)
                entry = dict(arm=arm,epoch=epoch,within=done,updates=steps,step_s=sec,loss=loss,
                             norm=norm,peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
                             micro=micro,accumulate=16//micro,remaining_h=left(s)/3600)
                print('UPDATE',json.dumps(entry),flush=True)
                write_json(RUN/'update.json',entry)
            if done%200==0 or done==steps:
                save()
    require(done==steps,'short training epoch')
    row = dict(arm=arm,epoch=epoch,micro=micro,updates=steps,
               step_s=(elapsed+time.monotonic()-start)/steps,
               peak_MiB=round(torch.cuda.max_memory_allocated()/2**20))
    write_json(final,row)
    return row


def train(s,data,tr,workers,push):
    cal = s['calibration']
    pilot = [r for r in cal['probes'] if r['micro']==cal['micro'] and r['ok']]
    while True:
        check(s)
        epoch = s['completed']+1
        e = str(epoch)
        if e not in s['plan']:
            rates = cadence(pilot,s['runs'])
            extra = more(left(s),s['reserve'],rates,epoch-1)
            if not extra and epoch>1:
                break
            last = s['plan'].get(str(epoch-1),dict(micro=cal['micro'],lr_factor=1.))
            if not extra:
                s['events'].append('Insufficient predicted time for a full pair. Attempt first sweep only.')
            factor = 1. if epoch==1 else lr_scale(extra,last['lr_factor'])
            s['plan'][e] = dict(micro=last['micro'],lr_factor=factor)
            s['forecast'] = dict(after=epoch-1,additional_pairs=extra,step_seconds=rates,
                                 seconds_remaining=int(left(s)),reserve=s['reserve'])
            print('BUDGET',s['forecast'],flush=True)
            write_json(STATE,s)
        try:
            for arm in ARMS:
                if any(r['arm']==arm and r['epoch']==epoch for r in s['runs']):
                    continue
                log(s,f'TRAIN_{arm}_{epoch}')
                row = train_one(s,arm,epoch,data,tr,workers)
                s['runs'].append(row)
                if arm==ARMS[-1]:
                    s['completed'] = epoch
                gc.collect()
                torch.cuda.empty_cache()
                log(s,f'SAVED_{arm}_{epoch}',push,True)
        except EvaluateNow:
            s['events'].append('Time or disk reserve reached before finishing epoch '+e+' locally.')
            break
        except torch.cuda.OutOfMemoryError:
            micro = s['plan'][e]['micro']
            if micro==2:
                raise
            # An epoch is comparable only when the batch partitions agree on both sides.
            s['plan'][e]['micro'] = micro//2
            s['runs'] = [r for r in s['runs'] if r['epoch']!=epoch]
            s['completed'] = epoch-1
            s['events'].append('OOM e'+e+' retry both arms at micro '+str(micro//2))
            log(s,'PAIRED_RETRY')
        gc.collect()
        torch.cuda.empty_cache()
    require(s['completed']>=1,'no complete matched pair')
    s['final_epoch'] = s['completed']
    s['selected'] = s['plan'][str(s['completed'])]['micro']
    log(s,'MATCHED_EVAL',push,True)


def evaluate(s,data,va,workers,push):
    e = s['final_epoch']
    for group in ('A','S'):
        if group=='S' and left(s)<1200 and not any(k.endswith('-S') for k in s['scores']):
            s['events'].append('S skipped to protect deadline')
            break
        for arm in ARMS:
            label = arm+'-'+group
            if label in s['scores']:
                continue
            check(s)
            folder = RUN/f'{arm}-eval-e{e:03}'
            log(s,'EVAL_'+label)
            if group=='A':
                model = load_ema(arm,checkpoint(s,arm,e),key(s,arm,e),PRE)
                predictions(model,data,va,IMAGES,s['selected'],workers,folder,lambda:check(s))
                del model
                gc.collect()
                torch.cuda.empty_cache()
            scores = replay(data,va,folder,group,lambda:check(s))
            require(all(isinstance(scores[k],(int,float)) and 0<=scores[k]<=100 for k in report.KEYS),
                    'invalid metrics')
            s['scores'][label] = scores
            log(s,'RESULT_'+label,push,True)
    require(all(a+'-A' in s['scores'] for a in ARMS),'incomplete comparison')
    log(s,'DONE' if len(s['scores'])==4 else 'DONE_A_ONLY',push,True)


def execute(s,args):
    require(s['version']==version() and s['torch']==str(torch.__version__),'changed code or torch')
    if args.push:
        report.validate()
    if s['phase'] in ('DONE','DONE_A_ONLY'):
        log(s,s['phase'],args.push,True)
        return
    check(s)
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA with BF16 required')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    free,total = torch.cuda.mem_get_info()
    require(free>.85*total,'selected GPU is already busy')
    limit = int(min(.92*total,free-1.5*2**30))
    torch.cuda.set_per_process_memory_fraction(limit/total)
    s['gpu'] = dict(name=torch.cuda.get_device_name(),total_MiB=round(total/2**20),cap_MiB=round(limit/2**20))
    log(s,'VERIFY',args.push,True)
    prepare(PRE,IMAGES,PRETRAIN_SHA,IMAGE_HASH,lambda:check(s))
    require(digest(IMAGES)==IMAGE_HASH,'Images.zip hash failed')
    require(shutil.disk_usage(RUN).free>=6*2**30,'free at least 6 GiB for local outputs')
    data,tr,va = index_data(LABELS,IMAGES,lambda:check(s))
    s['val_tiles'] = count(plan(data,va,0))
    print('DATA',len(tr),len(va),s['val_tiles'],s['gpu'],flush=True)
    if 'calibration' not in s:
        log(s,'CALIBRATING')
        cal = calibrate(data,tr,IMAGES,PRE,args.workers,limit,lambda:check(s))
        s['calibration'] = cal
        obs = [r for r in cal['probes'] if r['micro']==cal['micro'] and r['ok']]
        s['reserve'] = reserve_seconds(obs,s['val_tiles'])
        log(s,'CALIBRATED',args.push,True)
    if 'final_epoch' not in s:
        train(s,data,tr,args.workers,args.push)
    evaluate(s,data,va,args.workers,args.push)


def main():
    import fcntl
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--push',action='store_true')
    p.add_argument('--sync-only',action='store_true')
    p.add_argument('--workers',type=int,choices=range(1,17),default=min(12,os.cpu_count() or 4))
    args = p.parse_args()
    for path in (RUN,WORK):
        path.mkdir(parents=True,exist_ok=True)
    with (WORK/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        s = state()
        if args.sync_only:
            require(STATE.is_file(),'no saved run')
            require(report.publish(s,True),'sync failed')
            s['synced'] = True
            write_json(STATE,s)
            return
        if left(s)<210:
            print('Original time window closed. Use --sync-only for saved results.')
            return
        write_json(STATE,s)
        signal.alarm(max(1,int(left(s))-15))
        try:
            execute(s,args)
        except End as exc:
            log(s,str(exc),args.push,True)
        except Exception as exc:
            s['events'].append(type(exc).__name__)
            log(s,'BLOCKED')
            raise


if __name__=='__main__':
    main()
