"""Protocol shared by training, checkpoint import and result comparison."""
import hashlib
import json
import os
from pathlib import Path

from soda_formal.data import IMAGE_HASH,manifests,require,digest
from soda_formal.guard import WORK,REPO
from soda_formal.model import PRETRAIN_SHA
from soda_formal.train import LABELS,write_json
from .models import YOLO,Y_SHA,MODES

ROOT=WORK.parent/'aligned30'
OLD=REPO/'screen30_results'/'seed42'
STEPS=4548
SPLIT='45abe5fd9ee1fa6ee0278b33368fa4114e8612d6cef17d1e258bdf7ee6e09d13'
LEGACY='d88f42e7f49ba997355355955a357de234f19cbaee3795275b64e074aaf69d0b'
G3M='fbc8c6c1461c8366a4db0cbf6d36a0916f235c4ec1636e40cc05142323f2ca92'
ORIGINAL=('G0','G3o','G3v','H11','G3m')
# The previous worker used exactly this code hash. Read its artifacts only.
PRIOR='adee23569fa5ce3f985bf1c9bc77035ba053c84a17df522e223374efcde45268'
EPOCHS=(1,2,3,4,5)
MILESTONES=(1,3,5)
METRICS=('AP','AP50','AP75','APeS')
FORMAT='screen30-1 / fastdev512 / A / 800:650 / integer / score.02 / nms.5 / max100 / ES<=144'
TORCH='2.8.0+cu128'
PLANS={'first':('G0','Y11','YP2','BUTR'),
       'curves':('G0','G3o','Y11','YP2','BUTR'),
       'background':('G0','Q300','BG25'),
       'scale':('G0','G1','G2','G3o','G3v','G3m'),
       'edge':('G3o','H00','H10','H01','H11','K1')}


def read(p):return json.loads(p.read_text(encoding='utf8'))


def data():
    sizes,ids=manifests(LABELS)
    tr,va=ids['screen30'],ids['fastdev']
    require(hashlib.sha256(json.dumps([tr,va]).encode()).hexdigest()==SPLIT,'wrong split')
    return sizes,tr,va


def code():
    files=[*sorted((REPO/'soda_formal').glob('*.py')),REPO/'cross_tile_geometry.py',
           REPO/'configs/models/yolo11s-p2-soda.yaml']
    files.extend(REPO/'aligned30'/p for p in ('models.py','worker.py','protocol.py','checkpoints.py'))
    files.extend(sorted((REPO/'src').rglob('*.py')))
    return hashlib.sha256(b''.join(p.read_bytes().replace(b'\r\n',b'\n') for p in files)).hexdigest()


def check(row,mode,seed,epoch,version):
    import math
    require(mode in MODES and epoch in EPOCHS and seed in (41,42,43),'invalid experiment')
    cfg=row['config']
    old=mode in ORIGINAL and epoch==1 and seed==42 and cfg['code']==(G3M if mode=='G3m' else LEGACY)
    previous=cfg['code']==PRIOR and epoch in MILESTONES
    require(old or ((cfg['code']==version or previous) and cfg.get('protocol')==FORMAT),'unmatched version')
    require(row['eval']=='fastdev512 / group A / converted labels / no official ignore regions','evaluation')
    for key,value in dict(mode=mode,stage='screen',seed=seed,train=3344,tiles=72760,
                          effective=16,total=STEPS*epoch,manifest=SPLIT,torch=TORCH,
                          pretraining=Y_SHA if mode in YOLO else PRETRAIN_SHA).items():
        require(cfg[key]==value,'mismatched '+key)
    metrics=row['metrics']
    require(len(metrics['classes'])==9 and all(isinstance(x,(int,float)) and math.isfinite(x)
        and 0<=x<=100 for x in [metrics[k] for k in METRICS]+metrics['classes']),'invalid metrics')
    return row


def legacy(mode,version):
    folder=WORK/'runs'/f'screen_{mode}_s42'
    done=read(folder/'done.json')
    cfg=done['config']
    require(mode in ORIGINAL and cfg['code']==(G3M if mode=='G3m' else LEGACY),'wrong old code')
    require(not cfg['engineering_only'] and done['step']==STEPS and cfg['validation']==512 and
            cfg['eval_tiles']==11136 and done['result']['group']=='A','incomplete old run')
    record=pack(cfg,done['result'])
    check(record,mode,42,1,version)
    published=OLD/(mode+'.json')
    if published.exists():
        pub=read(published)
        require(pub['metrics']==record['metrics'] and all(cfg[k]==v for k,v in pub['config'].items()),
                'old result differs from Git')
    return folder,cfg,record


def pack(cfg,r):
    require(r['images']==512 and r['tiles']==11136 and r['group']=='A','incomplete eval')
    return dict(config=cfg,eval='fastdev512 / group A / converted labels / no official ignore regions',
                metrics={k:r[k] for k in (*METRICS,'classes')})


def publish(dest,obj):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        require(read(dest)==obj,'conflicting result '+str(dest))
    else:write_json(dest,obj)


def directory(seed,mode):return ROOT/f'seed{seed}'/mode


def result(seed,epoch,mode):
    return REPO/'aligned30_results'/f'seed{seed}'/f'e{epoch}'/(mode+'.json')
