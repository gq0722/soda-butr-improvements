"""One-shot, single-owner watcher for the verified archive and the 30% screen only."""
from pathlib import Path
import sys,os,time,json,zipfile,fcntl,subprocess
from datetime import datetime
from .adaptive import admissible, START_FREE
from .guard import WORK, ROOT, Pause, reserve, sample
from .data import IMAGE_HASH, digest, manifests, require
from .train import stamp, write_json, IMAGES, LABELS, PRE
from .model import PRETRAIN_SHA
from .assets import prepare
from .guard import REPO,GPU

PLAN=[('preflight','G0'),('preflight','H11')]+[('screen',m) for m in ('G0','G3v','G3o','H11')]


def log(state,**info):
    obj=dict(time=datetime.now().astimezone().isoformat(timespec='seconds'),state=state,**info)
    print(json.dumps(obj),flush=True)
    write_json(WORK/'status.json',obj)


def halt():
    if (WORK/'STOP').exists():
        log('STOPPED')
        sys.exit(0)


def verify():
    reserve()
    log('CHECK_ARCHIVE')
    initial=stamp(IMAGES)
    require(initial[2]==26754343886 and digest(IMAGES)==IMAGE_HASH,'full archive checksum')
    require(digest(PRE)==PRETRAIN_SHA,'weight checksum')
    sizes,ids=manifests(LABELS)
    with zipfile.ZipFile(IMAGES) as z,zipfile.ZipFile(LABELS) as f:
        require(z.testzip() is None,'image CRC')
        require(f.testzip() is None,'label CRC')
        wanted={Path(n).stem+'.jpg' for n in f.namelist() if n.startswith('labels/') and n.endswith('.txt')}
        require(len(wanted)==24828 and set(z.namelist())==wanted and len(z.namelist())==24828,'jpg membership')
        require(all(i+'.jpg' in wanted for i in sizes),'missing data')
        lab=set(f.namelist())
        require(all('labels/train/'+i+'.txt' in lab for i in sizes),'missing training label')
    require(initial==stamp(IMAGES),'archive modified')
    write_json(WORK/'verified.json',dict(stamp=initial,sha256=IMAGE_HASH))
    log('VERIFIED',images=len(wanted),train=len(ids['screen30']),val=len(ids['fastdev']))


def launch(stage,mode):
    tag=stage+'_'+mode+'_s42'
    done=WORK/'runs'/tag/'done.json'
    history=[]
    ceiling=2 if stage=='preflight' else 8
    delay=0
    while True:
        halt()
        if done.is_file():
            info=json.loads(done.read_text())
            cfg=info['config']
            require(cfg['mode']==mode and cfg['stage']==stage and cfg['seed']==42 and info['step']==cfg['total']==(3 if stage=='preflight' else 4548),'invalid completion')
            log('COMPLETE',run=tag,updates=info['step'])
            return
        if delay:
            time.sleep(delay)
            halt()
        try:
            free,util,_,peer=sample()
        except (Pause,subprocess.SubprocessError) as exc:
            history.clear()
            log('WAIT_RESOURCES',run=tag,reason=str(exc))
            delay=30
            continue
        if free<START_FREE:
            history.clear()
            delay=30
        else:
            history.append((free,util,peer))
            history=history[-6:]
            delay=5
        if not admissible(history):
            log('WAIT_RESOURCES',run=tag,free=free,util=util,samples=len(history),
                reason='VRAM' if free<START_FREE else 'waiting for stable idle capacity')
            continue
        history.clear()
        log('LAUNCH',run=tag,free=free,max_batch=ceiling)
        with (WORK/(tag+'.log')).open('a') as f:
            job=subprocess.Popen([sys.executable,'-B','-u','-m','soda_formal.train',
                                  '--stage',stage,'--mode',mode,'--seed','42','--max-batch',str(ceiling)],
                                 stdout=f,stderr=subprocess.STDOUT)
            log('RUNNING',run=tag,child=job.pid)
            rc=job.wait()
        if rc==75:
            log('YIELD',run=tag,seconds=120)
            delay=120
            continue
        if rc in (82,84) and rc-80<ceiling:
            ceiling=rc-80
            log('OOM_BACKOFF',run=tag,max_batch=ceiling)
            delay=60
            continue
        if rc or not done.is_file():raise RuntimeError(f'{tag} stopped rc={rc}; see {tag}.log')


def main():
    extra='--g3m' in sys.argv
    WORK.mkdir(parents=True,exist_ok=True)
    # Keep the repository as cwd for imports and relative paths.
    with (WORK/'queue.lock').open('a') as lock:
        if extra:
            print('Waiting for the original seed42 queue lock',flush=True)
            fcntl.flock(lock,fcntl.LOCK_EX)
            from .g3m import check_reference
            check_reference(WORK,REPO/'screen30_results'/'seed42')
        else:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (WORK/'queue.pid').write_text(str(os.getpid()))
        try:
            halt()
            manifests(LABELS)
            # Run CUDA capability detection in a short-lived subprocess. Otherwise
            # the long-lived watcher will look like a foreign GPU job to Guard.
            subprocess.run([sys.executable,'-B','-c',
                            "import torch,sys; from torchvision.ops import nms; "
                            "ok=torch.cuda.is_available() and torch.cuda.is_bf16_supported(); "
                            "print('CUDA BF16',ok); "
                            "ok or sys.exit('CUDA BF16 required')"],
                           check=True)
            os.environ.update(SODA_IMAGES=str(IMAGES),SODA_WEIGHTS=str(PRE),SODA_HOME=str(WORK.parent))
            subprocess.run(['nvidia-smi','-i',GPU,'--query-gpu=name','--format=csv'],check=True)
            log('PREPARE_ASSETS',seed=42)
            prepare(PRE,IMAGES,PRETRAIN_SHA,IMAGE_HASH,halt)
            if '--prepare-only' in sys.argv:
                verify()
                return
            while True:
                halt()
                try:
                    verify()
                    break
                except Pause as exc:
                    log('WAIT_RESOURCES',reason=str(exc))
                    time.sleep(30)
            plan=[('preflight','G3m'),('screen','G3m')] if extra else PLAN
            for stage,mode in plan:
                launch(stage,mode)
                if stage=='screen':
                    from .report import export
                    dest=REPO/'screen30_results'/'seed42'
                    if extra:
                        from .g3m import compare
                        export(WORK,dest,42,modes=('G3m',))
                        compare(dest)
                    else:
                        export(WORK,dest,42)
            log('G3M_DONE_REVIEW_REQUIRED' if extra else 'SCREEN_DONE_REVIEW_REQUIRED')
        except Exception as e:
            log('BLOCKED',reason=str(e))
            raise


if __name__=='__main__':main()
