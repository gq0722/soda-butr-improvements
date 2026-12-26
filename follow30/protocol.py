"""Isolation boundary. No old weights, predictions or progress files are ever written."""
import hashlib
import json
import math

from aligned30 import protocol as prev
from soda_formal.data import require
from soda_formal.guard import WORK, REPO
from soda_formal.model import PRETRAIN_SHA
from .models import BASE

ROOT = WORK.parent/'follow30'
OUT = REPO/'follow30_results'
PIN = '867e831333a52500515e80b302e12ec4a3f9a414d6495c9841ff1440dee4adb5'
REQUIRED = [('G2','G0'),('G3o','G2'),('G3o','G0'),('Q300','G0'),('BG25','G0'),
            ('BUTR','G0'),('G3o','G3m'),('H11','G3o')]
EXTRA = [('G1','G0'),('G1','BUTR'),('Q300','BUTR'),('G3m','G0'),('H11','G0')]
HISTORY = tuple(sorted({m for pair in REQUIRED+EXTRA for m in pair}))
SEEDS = (41,43)
FIELDS = ('AP','APeS')


def version():
    require(prev.code()==PIN,'aligned30 implementation differs from 8269706')
    files = [REPO/'aligned30/paired.py',REPO/'follow30/models.py',REPO/'follow30/worker.py',
             REPO/'follow30/protocol.py',REPO/'follow30/stats.py']
    return hashlib.sha256(PIN.encode()+b''.join(p.read_bytes().replace(b'\r\n',b'\n') for p in files)).hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def folder(seed,mode):
    return ROOT/f'seed{seed}'/mode


def historical(seed,mode):
    return seed==42 and mode in HISTORY


def history(mode):
    require(mode in HISTORY,'unknown reference')
    old = mode in ('G0','G3o','BUTR')
    path = REPO/'follow30/reference'/(mode+'.json') if old else prev.result(42,5,mode)
    row = prev.check(prev.read(path),mode,42,5,PIN)
    cfg = row['config']
    require(cfg['code']==(prev.PRIOR if old else PIN),'unexpected source for '+mode)
    require(cfg['validation']==512 and cfg['eval_tiles']==11136,'wrong development set')
    return row


def config(mode,seed,v,params):
    return dict(mode=mode,seed=seed,stage='screen',train=3344,tiles=72760,effective=16,
                validation=512,eval_tiles=11136,manifest=prev.SPLIT,torch=prev.TORCH,code=v,
                pretraining=PRETRAIN_SHA,protocol=prev.FORMAT,ultralytics=None,parameter_count=params)


def validate(row,mode,seed,epoch,v):
    require((seed==42 and mode in BASE) or
            (seed in SEEDS and mode in set(BASE)|set(BASE.values())), 'unplanned run')
    require(epoch in prev.EPOCHS,'invalid epoch')
    n = row['config']['parameter_count']
    require(isinstance(n,int) and n>0 and row['config']==dict(config(mode,seed,v,n),total=epoch*prev.STEPS),
            'mismatched training configuration')
    require(row['eval']==history('G0')['eval'],'evaluation protocol changed')
    r = row['metrics']
    require(len(r['classes'])==9 and all(math.isfinite(x) and 0<=x<=100 for x in
            [r[k] for k in prev.METRICS]+r['classes']),'invalid scores')
    return row


def reference(seed,mode,v):
    if historical(seed,mode):
        return history(mode)
    return validate(prev.read(folder(seed,mode)/'e5/done.json'),mode,seed,5,v)


def prediction(seed,mode,v):
    row = reference(seed,mode,v)
    recovery = folder(seed,mode)/'replay'
    if (recovery/'verified.json').exists():
        require(prev.read(recovery/'verified.json')==row,'changed recovery target')
        return recovery/'predictions_A.json'
    parent = prev.directory(seed,mode) if historical(seed,mode) else folder(seed,mode)
    path = parent/'e5'
    if (path/'done.json').exists():
        require(prev.read(path/'done.json')==row,'local summary differs from reference')
    return path/'predictions_A.json'


def select(rows):
    """Select once on seed 42. Do not use confirmation seeds to change the choice."""
    scores = {}
    for candidate,parent in BASE.items():
        diff = {k:rows[candidate]['metrics'][k]-rows[parent]['metrics'][k] for k in FIELDS}
        scores[candidate] = diff
    def rank(candidate):
        d = scores[candidate]
        return (min(d.values())>=0 and max(d.values())>0,d['AP'],d['APeS'])
    chosen = max(BASE,key=rank)
    return dict(candidate=chosen,parent=BASE[chosen],deltas=scores,nonregressing=rank(chosen)[0],
                rule='both nonnegative and at least one positive first, then delta AP, delta APeS, P1-P4 order',
                inputs=fingerprint({m:rows[m] for m in sorted(set(BASE)|set(BASE.values()))}))


def stages(choice):
    for i,m in enumerate(BASE,1):
        yield 'P'+str(i),42,m
    if choice:
        for seed in SEEDS:
            for m in (choice['parent'],choice['candidate']):
                yield 'P5',seed,m
