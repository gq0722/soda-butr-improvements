"""Dynamic microbatch selection. No hardware access in this module."""
import statistics

EFFECTIVE=16
RESERVE=6144
MARGIN=256
# Maximum total allocator reservation, not incremental allocations.
CAP={2:5120,4:6656,8:14336}
START_FREE=CAP[2]+RESERVE+MARGIN+512  # include initialization headroom


def admissible(samples):
    # Samples are (free MiB, busy %, other process id or None).
    if len(samples)<6:return False
    tail=samples[-6:]
    return (len({s[2] for s in tail})==1 and min(s[0] for s in tail)>=START_FREE
            and statistics.mean(s[1] for s in tail)<=50
            and sum(s[1]>=85 for s in tail)<=1 and tail[-1][1]<75)


def fits(batch,available):
    return available>=CAP[batch]+RESERVE+MARGIN


def split_cpu(batch,size):
    x,flags,targets,meta=batch
    if size not in CAP or len(x)!=EFFECTIVE or any(len(t)!=len(x) for t in batch[1:]):
        raise ValueError('expected exactly 16 ordered examples')
    for i in range(0,EFFECTIVE,size):
        yield (x[i:i+size],flags[i:i+size],targets[i:i+size],meta[i:i+size])


def pair_view(obj,start,total):
    # D-FINE has nested auxiliary outputs and shared non-batched tensors.
    if isinstance(obj,dict):
        return {k:v if k in ('up','reg_scale') else pair_view(v,start,total)
                for k,v in obj.items()}
    if isinstance(obj,list):return [pair_view(x,start,total) for x in obj]
    if hasattr(obj,'ndim') and obj.ndim and obj.shape[0]==total:
        return obj[start:start+2]
    return obj


class Controller:
    def __init__(self,ceiling=8):
        if ceiling not in CAP:raise ValueError('invalid batch ceiling')
        self.ceiling=ceiling
        self.current=2
        self.good=0
        self.slow=0
        self.busy=0
        self.last_change=0
        self.samples={b:[] for b in CAP}

    def observe(self,util,ratio=None):
        # Utilization must be sampled without our own kernels in flight.
        self.busy=self.busy+1 if util>=90 else 0
        if ratio is not None:
            self.slow=self.slow+1 if ratio>1.10 else 0
        self.good=self.good+1 if util<=35 and not self.slow else 0

    def record(self,seconds):
        a=self.samples[self.current]
        a.append(seconds)
        del a[:-10]

    def pick(self,step,available,shared,util):
        limit=min(self.ceiling,4 if shared else 8)
        old=self.current
        if not fits(2,available) or self.slow>=2 or self.busy>=2:return 0
        if self.slow or (shared and util>=75):
            limit=2
        while limit>2 and not fits(limit,available):limit//=2
        new=min(old,limit)
        if new==old and old>2 and step-self.last_change>=12:
            slow,fast=self.samples[old//2],self.samples[old]
            if len(slow)>=8 and len(fast)>=8 and statistics.median(fast)>1.05*statistics.median(slow):
                new=old//2
                self.ceiling=min(self.ceiling,new)
        if new==old and old<limit and step-self.last_change>=12 and self.good>=3:
            new=old*2
        if new!=old:
            self.current=new
            self.samples[new].clear()
            self.last_change=step
            self.good=0
        return new
