"""Keep prior runs read-only. Each full epoch has an immutable resume point."""
import os
import shutil

from soda_formal.train import restore
from soda_formal.data import digest,require
from .protocol import PRIOR,STEPS,ORIGINAL,legacy,read


def snapshot(last,epoch):
    # save() creates a new file then replaces last.pt, so the old inode stays immutable.
    path=last.parent/f'epoch-{epoch:02d}.pt'
    if path.exists():
        require(path.samefile(last) or digest(path)==digest(last),'conflicting epoch snapshot')
        return path
    try:
        os.link(last,path)
    except FileExistsError:
        raise
    except OSError:
        tmp=path.with_suffix('.copying')
        shutil.copyfile(last,tmp)
        require(digest(tmp)==digest(last),'snapshot copy failed')
        os.replace(tmp,path)
    return path


def newest(out,mode,seed):
    folder=out/'checkpoints-v2'
    if (folder/'last.pt').exists():return folder/'last.pt'
    copies=sorted(folder.glob('epoch-*.pt'))
    if copies:return copies[-1]
    if (out/'last.pt').exists():return out/'last.pt'
    if seed==42 and mode in ORIGINAL:
        from .protocol import WORK
        return WORK/'runs'/f'screen_{mode}_s42'/'last.pt'
    return None


def resume(out,model,opt,config,device):
    mode,seed=config['mode'],config['seed']
    p=newest(out,mode,seed)
    if p is None:
        require(not any(out.glob('e*/done.json')),'missing trained checkpoint')
        return 0
    current=p.parent==out/'checkpoints-v2'
    if current:
        expected=config
    elif p.parent==out:
        expected=dict(config,code=PRIOR)
        require(read(out/'config.json')==expected,'previous training configuration mismatch')
    else:
        folder,expected,_=legacy(mode,config['code'])
        require(p==folder/'last.pt','unexpected old checkpoint')
    step=restore(p,model,opt,expected,device)
    if current:
        if step%STEPS==0:snapshot(p,step//STEPS)
    elif p.parent!=out:
        require(step==STEPS,'wrong old checkpoint')
    return step
