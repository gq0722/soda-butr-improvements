"""Cooperative QoS: no changes to other processes, power, clocks or global limits."""
import os, re, shutil, subprocess, time, statistics
from datetime import datetime
from pathlib import Path
from .adaptive import Controller, CAP, RESERVE, START_FREE, fits

REPO=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('SODA_HOME', REPO/'.soda-screen30')).resolve()
WORK=ROOT/'worker42'
GPU=os.environ.get('CUDA_VISIBLE_DEVICES','0')
# Optional monitoring on a shared host. On the new machine require an idle GPU.
VLOG=Path(os.environ['SODA_PEER_LOG']) if os.environ.get('SODA_PEER_LOG') else None
PEER_PREFIX=os.environ.get('SODA_PEER_PREFIX')
MIB=2**20

class Pause(RuntimeError):pass


def entries():
    if not VLOG or not VLOG.is_file():return []
    with VLOG.open('rb') as f:
        f.seek(max(0,VLOG.stat().st_size-131072))
        txt=f.read().decode(errors='replace')
    txt=re.split(r'(?m)^\[\d+/\d+\] ',txt)[-1]
    matches=re.findall(r'(?m)^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ iter=(\d+)/(\d+) ',txt)
    return [(datetime.fromisoformat(t).timestamp(),int(i),int(n)) for t,i,n in matches[-30:]]


def pace(rows):
    # Compare logged training iterations only, exclude phase transitions/validation.
    return [(b[0],(b[0]-a[0])/50) for a,b in zip(rows,rows[1:])
            if a[2]==b[2] and b[1]-a[1]==50 and a[1]%1000 and b[0]>a[0]]


def reserve():
    if (WORK/'STOP').exists():raise Pause('operator STOP')
    if shutil.disk_usage(ROOT).free<24*2**30:raise Pause('disk reserve below 24 GiB')
    c=Path('/sys/fs/cgroup')
    if (c/'memory.current').is_file() and (c/'memory.max').is_file():
        limit=(c/'memory.max').read_text().strip()
        if limit.isdecimal() and int((c/'memory.current').read_text())>int(limit)*.94:
            stats=dict(row.split() for row in (c/'memory.stat').read_text().splitlines())
            if int(stats.get('anon',0))>.90*int(limit):raise Pause('container RAM pressure')


def sample():
    try:
        return _sample()
    except (subprocess.SubprocessError,OSError,ValueError) as exc:
        raise Pause('resource monitoring unavailable: '+str(exc)) from exc


def _sample():
    reserve()
    line=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-gpu=memory.free,utilization.gpu,temperature.gpu',
                                  '--format=csv,noheader,nounits'],text=True,timeout=8)
    free,util,temp=map(int,line.strip().split(','))
    if temp>=81:raise Pause('GPU temperature')
    processes=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-compute-apps=pid,process_name',
                                       '--format=csv,noheader'],text=True,timeout=8)
    # Desktop compositor holds a small persistent GPU context; not a training peer.
    DESKTOP = frozenset({'gnome-remote-desktop-daemon', 'gnome-shell', 'Xorg', 'Xvfb'})
    other=[v for v in processes.splitlines() if v.strip()
           and v.split(',')[0].strip()!=str(os.getpid())
           and v.split(',',1)[-1].strip().rsplit('/',1)[-1] not in DESKTOP]
    if len(other)>1 or (other and (not PEER_PREFIX or not VLOG or not other[0].split(',',1)[-1].strip().startswith(PEER_PREFIX))):
        raise Pause('new GPU workload')
    rows=entries() if other else []
    if other and (not rows or time.time()-rows[-1][0]>240 or len(pace(rows))<4):
        raise Pause('cannot measure other job throughput')
    if other and rows[-1][2]-rows[-1][1]<=100:
        raise Pause('peer nearing job change')
    if not other and VLOG and VLOG.is_file() and time.time()-VLOG.stat().st_mtime<120:
        raise Pause('waiting for peer job transition')
    peer=other[0].split(",")[0].strip() if other else None
    return free,util,rows,peer


class Guard:
    def __init__(self,enabled=True,ceiling=8):
        self.enabled=enabled
        self.next=self.probe_at=0
        self.delay=0.
        self.base=None
        self.peer=None
        self.last=0
        self.cpu=None
        self.high_cpu=0
        self.controller=Controller(ceiling)
        self.util=0
        if enabled:
            free,util,rows,self.peer=sample()
            if free<START_FREE or util>=85:raise Pause('resources changed at entry')
            self.util=util
            if rows:
                self.base=statistics.median(v for _,v in pace(rows)[-10:])
                self.last=rows[-1][0]
                self.delay=.35
            print('Start reserve',free,'MiB, baseline seconds/iter',self.base,flush=True)

    def budget(self,batch):
        import torch
        free,total=torch.cuda.mem_get_info()
        available=(free+torch.cuda.memory_reserved())//MIB
        if free<RESERVE*MIB or not fits(batch,available):raise Pause('VRAM reserve')
        torch.cuda.set_per_process_memory_fraction(CAP[batch]*MIB/total,0)

    def poll(self,clean=False):
        free,util,rows,peer=sample()
        if peer!=self.peer:raise Pause('peer identity changed')
        if free<RESERVE:raise Pause('GPU memory reserve')
        now=time.monotonic()
        stat=Path('/sys/fs/cgroup/cpu.stat')
        usage=int(dict(row.split() for row in stat.read_text().splitlines()).get('usage_usec',0)) if stat.is_file() else 0
        if self.cpu:
            cpu=(usage-self.cpu[1])/1e6/max(.01,now-self.cpu[0])
            self.high_cpu=self.high_cpu+1 if cpu>12 else 0
            if self.high_cpu>=3:raise Pause('container CPU high')
        self.cpu=(now,usage)
        ratio=None
        if peer:
            recent=[v for t,v in pace(rows) if t>self.last]
            if recent:
                self.last=rows[-1][0]
                ratio=statistics.median(recent)/self.base
                self.controller.slow=self.controller.slow+1 if ratio>1.10 else 0
                if self.controller.slow>=2:raise Pause('other job slower >10% twice')
                if self.controller.slow:print('BACKOFF peer time ratio',round(ratio,3),flush=True)
        if clean:
            self.util=util
            self.controller.observe(util)
            if self.controller.busy>=2:raise Pause('sustained external GPU load')
        if peer:
            self.delay=1. if self.controller.slow or self.util>=75 else .35
        if clean and self.controller.busy:self.delay=max(self.delay,1.)
        elif not peer:self.delay=0.
        self.next=now+4

    def probe(self):
        import torch
        # Probe roughly every 20 s, after at least 1.1 s with no GPU work of our own.
        # nvidia-smi reports whole-card utilization, not the other process alone.
        if time.monotonic()>=self.probe_at:
            torch.cuda.synchronize()
            time.sleep(1.1)
            self.poll(clean=True)
            self.probe_at=time.monotonic()+20

    def choose(self,step):
        if not self.enabled:return 2
        import torch
        self.probe()
        old=self.controller.current
        free=torch.cuda.mem_get_info()[0]//MIB
        available=free+torch.cuda.memory_reserved()//MIB
        new=self.controller.pick(step,available,self.peer is not None,self.util)
        if not new:raise Pause('cannot maintain resource margin')
        if new!=old:
            torch.cuda.empty_cache()
            print('BATCH_CHANGE',step,old,'->',new,'acc',16//new,'free',free,
                  'available',available,'util',self.util,flush=True)
        self.budget(new)
        return new

    def before(self):
        if not self.enabled:return
        import torch
        if (WORK/'STOP').exists():raise Pause('STOP')
        if self.controller.ceiling==2:self.probe()
        free=torch.cuda.mem_get_info()[0]//MIB
        if free<RESERVE or not fits(self.controller.current,free+torch.cuda.memory_reserved()//MIB):
            raise Pause('insufficient VRAM for current microbatch')
        if time.monotonic()>=self.next:self.poll()

    def after(self):
        if self.enabled:
            import torch
            torch.cuda.synchronize()
            if torch.cuda.mem_get_info()[0]<RESERVE*MIB:raise Pause('low VRAM after microbatch')
            if self.delay:time.sleep(self.delay)
