"""Matched, separately trained G3m control for the seed42 G3o run."""
import json
import os
from .report import MODES

FIELDS=('seed','stage','train','tiles','effective','total','manifest','torch','pretraining')
KEYS=('APeS','AP','AP50','AP75')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check_reference(work,dest):
    import torch
    from .model import PRETRAIN_SHA
    for mode in MODES:
        source=work/'runs'/f'screen_{mode}_s42'/'done.json'
        if not source.is_file():
            raise RuntimeError(f'First finish the original queue or check SODA_HOME: {source}')
        info=read(source)
        ref=read(dest/(mode+'.json'))
        c=info['config']
        if not (info['step']==c['total']==4548 and c['mode']==mode and c['seed']==42
                and c['stage']=='screen' and not c['engineering_only']
                and c['torch']==str(torch.__version__) and c['pretraining']==PRETRAIN_SHA
                and all(c[k]==v for k,v in ref['config'].items())
                and all(info['result'][k]==v for k,v in ref['metrics'].items())):
            raise ValueError(f'{mode} or environment differs from published seed42 results')


def compare(dest):
    new=read(dest/'G3m.json')
    delta={}
    for name in ('G3o','G0'):
        ref=read(dest/(name+'.json'))
        a,b=ref['config'],new['config']
        if not (a['mode']==name and b['mode']=='G3m' and ref['eval']==new['eval']
                and all(a[k]==b[k] for k in FIELDS)):
            raise ValueError('unmatched protocol or environment')
        delta[name+'-G3m']={k:ref['metrics'][k]-new['metrics'][k] for k in KEYS}
    out=dict(primary='G3o-G3m APeS',unit='AP points',seed=42,delta=delta,
             baseline_code=a['code'],control_code=b['code'])
    path=dest/'G3m_comparison.json'
    if path.exists() and read(path)!=out:raise ValueError('conflicting comparison')
    if not path.exists():
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(out,allow_nan=False,indent=2)+'\n',encoding='utf8')
        os.replace(tmp,path)
    print('Matched differences',delta,flush=True)
    return out
