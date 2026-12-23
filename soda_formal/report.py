"""Export only finished screen measurements, never weights, predictions, paths or logs."""
from pathlib import Path
import argparse
import math
import json
import os

MODES=('G0','G3v','G3o','H11')


def export(work,dest,seed,modes=MODES):
    exported=[]
    reference=None
    for mode in modes:
        source=work/'runs'/f'screen_{mode}_s{seed}'/'done.json'
        if not source.is_file():continue
        info=json.loads(source.read_text())
        c=info['config']
        r=info['result']
        if not (c['mode']==mode and c['stage']=='screen' and c['seed']==seed
                and c['train']==3344 and c['tiles']==72760 and c['effective']==16
                and not c['engineering_only'] and info['step']==c['total']==4548
                and r['images']==512 and r['tiles']==11136 and r['group']=='A'):
            raise ValueError('unexpected protocol in '+str(source))
        identity=tuple(c[k] for k in ('manifest','code','torch','pretraining'))
        if reference and reference!=identity:raise ValueError('inconsistent experiments')
        reference=identity
        metrics={k:r[k] for k in ('AP','AP50','AP75','APeS','classes')}
        if len(metrics['classes'])!=9 or not all(isinstance(v,(float,int)) and math.isfinite(v) and 0<=v<=100
                for v in [metrics[k] for k in ('AP','AP50','AP75','APeS')]+[v for v in metrics['classes'] if v is not None]):
            raise ValueError('invalid metrics')
        obj={'config':{k:c[k] for k in ('mode','stage','seed','train','tiles','effective','total','manifest',
                                         'code','torch','pretraining')},
             'eval':'fastdev512 / group A / converted labels / no official ignore regions',
             'metrics':metrics}
        dest.mkdir(parents=True,exist_ok=True)
        target=dest/(mode+'.json')
        if target.exists():
            if json.loads(target.read_text())!=obj:raise ValueError('conflicting result: '+str(target))
        else:
            tmp=target.with_suffix('.tmp')
            tmp.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n',encoding='utf8')
            os.replace(tmp,target)
        exported.append(mode)
    print('Exported',exported,flush=True)
    return exported


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('--seed',required=True,type=int,choices=(41,42))
    args=p.parse_args()
    export(args.work,Path('screen30_results')/f'seed{args.seed}',args.seed)
