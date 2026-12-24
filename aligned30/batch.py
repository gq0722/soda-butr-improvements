"""Continue seed42 on one GPU with per-epoch evaluation, local checkpoints and optional Git sync."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from soda_formal.data import require
from soda_formal.guard import WORK
from soda_formal.train import write_json
from . import sync
from .checkpoints import newest
from .protocol import (ROOT,PRIOR,STEPS,ORIGINAL,check,code,directory,legacy,
                       read,result)
from .report import render,table

CATCHUP=('G2','G1','Q300','BG25','G3m','G3v','H11')
MODES=('G0','G2','G1','G3o','Q300','BG25','BUTR','Y11','YP2','G3m','G3v','H11')
PAIRS=(('G2','G0'),('G2','G1'),('G3o','G2'),('G3o','G0'),('Q300','G0'),
       ('BG25','G0'),('BUTR','G0'),('YP2','Y11'),('G3o','G3m'),('H11','G3o'))
SEED=42
REPORT=result(SEED,3,'G0').parents[1]/'BATCH.md'


def jobs():
    # Each adjacent pair of epochs reuses the same model and optimizer, with an eval in between.
    return [(mode,e) for group,epochs in ((CATCHUP,(2,3)),(MODES,(4,5)))
            for mode in group for e in epochs]


def starting_epoch(mode):
    return 1 if mode in CATCHUP else 3


def precheck(mode,version):
    """Never silently retrain from scratch or fill in an already-passed epoch."""
    start=starting_epoch(mode)
    out=directory(SEED,mode)
    old=mode in ORIGINAL and start==1
    if old:
        _,cfg,record=legacy(mode,version)
    else:
        record=check(read(out/f'e{start}'/'done.json'),mode,SEED,start,version)
        cfg=read(out/'config.json')
        require(cfg=={k:v for k,v in record['config'].items() if k!='total'},'bad prior config')
        require(cfg['code']==PRIOR,'unrecognized original run')
    base=table(SEED,start,version)[mode]
    require(record['metrics']==base['metrics'] and all(cfg.get(k)==v for k,v in base['config'].items()
            if old or k!='total'),'server and reference disagree')
    last=newest(out,mode,SEED)
    require(last is not None and last.is_file(),'missing last.pt')
    state=torch.load(last,map_location='meta',weights_only=True,mmap=True)
    step=state['step']
    if last.parent==out/'checkpoints-v2':
        new=read(last.parent/'config.json')
        require(new['code']==version and new['mode']==mode and new['seed']==SEED,'new config mismatch')
        require(state['config']==new,'wrong checkpoint config')
    else:
        require(state['config']==cfg and step==start*STEPS,'previous checkpoint mismatch')
    require({'optimizer','model','cuda','cpu'}<=state.keys(),'incomplete state')
    done=start
    for e in range(start+1,6):
        folder=out/f'e{e}'
        if not (folder/'done.json').exists():break
        row=check(read(folder/'done.json'),mode,SEED,e,version)
        require(row['config']['code']==version,'wrong version in batch endpoint')
        require((out/'checkpoints-v2'/f'epoch-{e:02d}.pt').is_file(),'missing epoch checkpoint')
        done=e
    require(done*STEPS<=step<=min(done+1,5)*STEPS,'checkpoint and completed epochs differ')
    return step


def scorecard(version,errors,paired):
    rows={e:table(SEED,e,version) for e in range(1,6)}
    count=sum(m in rows[e] for m,e in jobs())
    lines=['# 交通小目标检测 · 续训进度','',
           f'种子 42，新增训练与评测已完成 {count} / {len(jobs())} 个模型轮次。',
           '每个单元格依次显示总体 AP 和极小目标 AP。第 2 轮仅补跑原来停在第 1 轮的七组。','',
           '|模型|第 1 轮|第 2 轮|第 3 轮|第 4 轮|第 5 轮|','|---|---:|---:|---:|---:|---:|']
    for m in MODES:
        cells=[]
        for e in range(1,6):
            if m in rows[e]:
                r=rows[e][m]['metrics']
                cells.append(f"{r['AP']:.3f} / {r['APeS']:.3f}")
            else:cells.append('未留存' if e==2 and m not in CATCHUP else '待测')
        lines.append('|'+m+'|'+'|'.join(cells)+'|')
    lines+=['','## 相同轮次的差值','',
            '每格为左侧模型减右侧模型的总体 AP 和极小目标 AP，单位为 AP 点。','',
            '|模型对照|第 1 轮|第 3 轮|第 5 轮|','|---|---:|---:|---:|']
    for left,right in PAIRS:
        cells=[]
        for e in (1,3,5):
            if left in rows[e] and right in rows[e]:
                a,b=rows[e][left]['metrics'],rows[e][right]['metrics']
                cells.append(' / '.join(f'{a[k]-b[k]:+.3f}' for k in ('AP','APeS')))
            else:cells.append('待测')
        lines.append('|'+left+' − '+right+'|'+'|'.join(cells)+'|')
    if errors:lines+=['','需要检查本地日志的任务包括 '+'、'.join(sorted(errors))+'。']
    if paired:
        lines+=['','## 配对图像抽样','',
                '|轮次|比较|总体 AP 差值的 95% 区间|极小目标 AP 差值的 95% 区间|','|---|---|---:|---:|']
        for e,left,right in sorted(paired):
            r=read(pairfile(e,left,right))
            cells=[' ~ '.join(f'{v:+.3f}' for v in r[k]['interval95']) for k in ('AP','APeS')]
            lines.append(f'|{e}|{left} − {right}|'+'|'.join(cells)+'|')
    lines+=['','仅比较同一训练预算。开发集抽样区间不代表跨种子稳定性，尚未进入全量训练。']
    tmp=REPORT.with_suffix('.tmp')
    tmp.write_text(chr(10).join(lines)+chr(10),encoding='utf8')
    os.replace(tmp,REPORT)
    return count


def pairfile(e,left,right):
    return result(SEED,e,left).parent/f'paired_{left}_{right}.json'


def publish_progress(version,errors,paired,push,message):
    count=scorecard(version,errors,paired)
    paths=[REPORT]
    for m,e in jobs():
        p=result(SEED,e,m)
        if p.exists():paths.extend([p,p.parent/'README.md',p.parent/'comparison.html'])
    paths.extend(pairfile(*p) for p in paired)
    ok=True
    if push:
        try:
            print('SYNC',sync.sync(paths,message),flush=True)
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            ok=False
            print('SYNC_PENDING',type(exc).__name__,'local results retained, retry at next checkpoint',flush=True)
    write_json(ROOT/'batch-progress.json',dict(finished=count,total=len(jobs()),issues=sorted(errors),
               paired=len(paired),push=push,synced=ok if push else None,updated=time.time()))
    return count,ok

def compare(e,left,right,version):
    output=pairfile(e,left,right)
    if not output.exists():
        cmd=[sys.executable,'-B','-u','-m','aligned30.paired',left,right,'--epoch',str(e),'--seed','42']
        with (ROOT/'paired-batch.log').open('a') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    r=read(output)
    require((r['left'],r['right'],r['seed'],r['epoch'],r['images'],r['draws'])==
            (left,right,SEED,e,512,1000),'paired report mismatch')
    rows=table(SEED,e,version)
    for k in ('AP','APeS'):
        diff=rows[left]['metrics'][k]-rows[right]['metrics'][k]
        require(abs(r[k]['delta']-diff)<.001,'paired metric mismatch')


def run(args,version):
    from . import queue as q
    errors={}
    paired=[]
    if args.push:sync.validate()
    if args.sync_only:
        error_file=ROOT/'batch-errors.json'
        if error_file.exists():errors=read(error_file)
        for e in (3,5):
            for l,r in PAIRS:
                if pairfile(e,l,r).is_file():
                    compare(e,l,r,version)
                    paired.append((e,l,r))
        _,ok=publish_progress(version,errors,paired,True,'Sync saved seed42 batch results')
        if not ok:raise RuntimeError('Git sync still pending')
        return
    q.halt()
    blocked=set()
    for mode in MODES:
        try:
            step=precheck(mode,version)
            print('RESUME_CHECK',mode,step,flush=True)
        except Exception as exc:
            blocked.add(mode)
            errors[mode]=str(exc)
            print('UNAVAILABLE',mode,repr(exc),flush=True)
    require(len(blocked)<len(MODES),'no usable checkpoints, verify original SODA_HOME')
    remaining=[m for m in MODES if m not in blocked]
    q.prepare(remaining)
    # Publish the initial scorecard before the first long epoch. Preserve existing paired
    # reports on rerun, without repeating bootstrap computations.
    for e in (3,5):
        for left,right in PAIRS:
            if pairfile(e,left,right).is_file():
                compare(e,left,right,version)
                paired.append((e,left,right))
    publish_progress(version,errors,paired,args.push,'Start or resume seed42 batch')
    for mode,e in jobs():
        if (ROOT/'DRAIN').exists():
            q.status('DRAINED')
            return
        if mode in blocked:continue
        q.halt()
        require(code()==version,'code changed during batch')
        tag=f'{mode}-e{e}'
        try:
            path=result(SEED,e,mode)
            known=path.exists()
            q.endpoint(mode,SEED,e,version)
            require((directory(SEED,mode)/'checkpoints-v2'/f'epoch-{e:02d}.pt').is_file(),
                    'epoch checkpoint missing')
            render(SEED,e,version)
        except Exception as exc:
            print('MODEL_FAILED',tag,repr(exc),flush=True)
            errors[tag]=str(exc)
            blocked.add(mode)
            write_json(ROOT/'batch-errors.json',errors)
            continue
        if not known:
            publish_progress(version,errors,paired,args.push,'Report seed42 '+tag)
            if (ROOT/'DRAIN').exists():
                q.status('DRAINED',run=tag)
                return
    if not args.no_pairs:
        for e in (3,5):
            listing=table(SEED,e,version)
            for left,right in PAIRS:
                q.halt()
                if (ROOT/'DRAIN').exists():
                    q.status('DRAINED')
                    return
                if left not in listing or right not in listing or (e,left,right) in paired:continue
                tag=f'{left}-{right}-e{e}'
                q.status('PAIRED',run=tag)
                try:
                    compare(e,left,right,version)
                    paired.append((e,left,right))
                except Exception as exc:
                    errors[tag]=str(exc)
                    print('PAIRED_FAILED',tag,repr(exc),flush=True)
            publish_progress(version,errors,paired,args.push,f'Add seed42 paired intervals for epoch {e}')
    write_json(ROOT/'batch-errors.json',errors)
    count,synced=publish_progress(version,errors,paired,args.push,'Finish seed42 batch scorecard')
    if errors or count!=len(jobs()) or not synced:
        q.status('PARTIAL',completed=count,issues=sorted(errors),sync_pending=not synced)
        raise SystemExit(1)
    q.status('BATCH_DONE',completed=count,paired=len(paired),pushed=args.push)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--push',action='store_true',help='sync generated reports on the dedicated result branch')
    p.add_argument('--no-pairs',action='store_true',help='skip post-training bootstrap')
    p.add_argument('--sync-only',action='store_true',help='retry publishing saved results without training')
    p.add_argument('--plan',action='store_true',help='print the queue without touching GPU, data or Git')
    args=p.parse_args(argv)
    if args.plan:
        for i,(mode,e) in enumerate(jobs(),1):print(i,mode,e,e*STEPS)
        return
    import fcntl
    from .queue import status
    ROOT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'queue.lock').open('a') as lock:
        print('Waiting for the existing aligned30 lock',flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            if (ROOT/'DRAIN').exists() and not args.sync_only:
                status('DRAINED')
                return
            run(args,code())
        except Exception as exc:
            status('BLOCKED',reason=str(exc))
            raise


if __name__=='__main__':main()
