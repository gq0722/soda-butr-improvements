"""Small CPU states and temporary Git repositories only. No real training outputs are created."""
import contextlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
# The training backend globally aliases pycocotools to faster_coco_eval.
# Capture the same reference evaluator as the separate paired worker first.
from . import paired
from soda_formal.train import save,write_json
from . import batch,protocol as p,sync
from .checkpoints import resume,snapshot
from .report import table


def state():
    m=torch.nn.Linear(2,1)
    opt=torch.optim.AdamW(m.parameters())
    m(torch.ones(1,2)).sum().backward()
    opt.step()
    return m,opt


class PairedWorkerTests(unittest.TestCase):
    def test_paired_worker_uses_image_records(self):
        check="from aligned30.paired import COCOeval;print(COCOeval.__module__)"
        got=subprocess.check_output([sys.executable,'-B','-c',check],text=True)
        self.assertEqual(got.strip().splitlines()[-1], 'pycocotools.cocoeval')
        self.assertEqual(paired.COCOeval.__module__, 'pycocotools.cocoeval')


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.ctx=contextlib.ExitStack()
        self.addCleanup(self.ctx.close)
        self.tmp=Path(self.ctx.enter_context(tempfile.TemporaryDirectory()))
        self.version=p.code()

    def test_plan(self):
        plan=batch.jobs()
        self.assertEqual(len(plan),38)
        self.assertEqual(plan[:4],[('G2',2),('G2',3),('G1',2),('G1',3)])
        self.assertEqual(len(set(plan)),38)
        for mode in batch.MODES:
            self.assertEqual([e for m,e in plan if m==mode],list(range(batch.starting_epoch(mode)+1,6)))

    def test_save_and_recover(self):
        m,opt=state()
        v2=self.tmp/'checkpoints-v2'
        v2.mkdir()
        path=v2/'last.pt'
        cfg=dict(mode='G2',seed=42,code=self.version)
        save(path,m,opt,cfg,2*p.STEPS,'cpu')
        copy=snapshot(path,2)
        with torch.no_grad():m.weight.add_(9)
        save(path,m,opt,cfg,2*p.STEPS+50,'cpu')
        self.assertEqual(torch.load(copy,weights_only=True)['step'],2*p.STEPS)
        self.assertEqual(resume(self.tmp,m,opt,cfg,'cpu'),2*p.STEPS+50)
        with self.assertRaises(ValueError):snapshot(path,2)
        path.unlink()
        self.assertEqual(resume(self.tmp,m,opt,cfg,'cpu'),2*p.STEPS)
        self.assertEqual(len(opt.state),2)
        with self.assertRaises(ValueError):resume(self.tmp,m,opt,dict(cfg,seed=43),'cpu')

    def test_immutable_fallback(self):
        m,opt=state()
        src=self.tmp/'last.pt'
        save(src,m,opt,{},1,'cpu')
        with patch('aligned30.checkpoints.os.link',side_effect=OSError('no hard links')):
            pth=snapshot(src,1)
        self.assertEqual(src.read_bytes(),pth.read_bytes())

    def fake_inputs(self):
        self.root=self.tmp/'data'
        self.root.mkdir()
        repo=self.tmp/'code'
        # Build only the pre-batch input fixture. Results branches also contain
        # completed jobs, which must not be treated as local simulated outputs.
        for m in batch.MODES:
            for e in sorted({1,batch.starting_epoch(m)}):
                src=p.result(42,e,m)
                if not src.is_file():
                    continue  # Original e1 summaries use screen30_results.
                dest=repo/src.relative_to(p.REPO)
                dest.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(src,dest)
        for folder in ('soda_formal','aligned30','src'):
            shutil.copytree(p.REPO/folder,repo/folder,ignore=shutil.ignore_patterns('__pycache__','*.so','*.pyd'))
        for name in ('cross_tile_geometry.py','configs/models/yolo11s-p2-soda.yaml'):
            (repo/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p.REPO/name,repo/name)
        if sys.platform=='win32':
            self.ctx.enter_context(patch.dict(sys.modules,{'fcntl':SimpleNamespace()}))
        from . import queue
        for module,key,val in ((p,'ROOT',self.root),(p,'WORK',self.tmp/'old'),(p,'REPO',repo),
                               (batch,'ROOT',self.root),(queue,'ROOT',self.root),(queue,'WORK',self.tmp/'old'),
                               (batch,'REPORT',repo/'aligned30_results/seed42/BATCH.md')):
            self.ctx.enter_context(patch.object(module,key,val))
        for mode in batch.MODES:
            start=batch.starting_epoch(mode)
            row=table(42,start,self.version)[mode]
            cfg=dict(row['config'])
            if mode in p.ORIGINAL and start==1:
                folder=p.WORK/'runs'/f'screen_{mode}_s42'
                folder.mkdir(parents=True)
                cfg.update(engineering_only=False,validation=512,eval_tiles=11136)
                write_json(folder/'done.json',dict(config=cfg,step=p.STEPS,result=dict(
                    row['metrics'],images=512,tiles=11136,group='A')))
            else:
                folder=p.directory(42,mode)
                (folder/f'e{start}').mkdir(parents=True)
                write_json(folder/f'e{start}'/'done.json',row)
                cfg.pop('total')
                write_json(folder/'config.json',cfg)
            save(folder/'last.pt',*state(),cfg,start*p.STEPS,'cpu')
        return queue

    def test_whole_queue(self):
        q=self.fake_inputs()
        for mode in batch.MODES:
            self.assertEqual(batch.precheck(mode,self.version),batch.starting_epoch(mode)*p.STEPS)
        executed=[]
        def pretend(mode,seed,epoch,version):
            out=p.directory(seed,mode)
            target=out/f'e{epoch}'/'done.json'
            if target.exists():return
            executed.append((mode,epoch))
            old=table(42,batch.starting_epoch(mode),version)[mode]
            cfg=dict(old['config'],code=version,protocol=p.FORMAT)
            cfg.pop('total')
            dest=out/'checkpoints-v2'
            dest.mkdir(exist_ok=True,parents=True)
            p.publish(dest/'config.json',cfg)
            m,opt=state()
            self.assertEqual(resume(out,m,opt,cfg,'cpu'),(epoch-1)*p.STEPS)
            save(dest/'last.pt',m,opt,cfg,epoch*p.STEPS,'cpu')
            snapshot(dest/'last.pt',epoch)
            report=dict(old,config=dict(cfg,total=epoch*p.STEPS))
            p.publish(target,report)
            p.publish(p.result(seed,epoch,mode),report)
            self.assertEqual(batch.precheck(mode,version),epoch*p.STEPS)
        args=SimpleNamespace(push=False,sync_only=False,no_pairs=True)
        with patch.object(q,'prepare'),patch.object(q,'endpoint',side_effect=pretend),patch('builtins.print'):
            batch.run(args,self.version)
            batch.run(args,self.version)
        self.assertEqual(executed,batch.jobs())
        self.assertEqual(p.read(batch.ROOT/'status.json')['state'],'BATCH_DONE')
        self.assertIn('38 / 38',batch.REPORT.read_text(encoding='utf8'))

    def test_model_isolation(self):
        q=self.fake_inputs()
        unavailable=p.directory(42,'G1')/'last.pt'
        unavailable.unlink()
        args=SimpleNamespace(push=False,sync_only=False,no_pairs=True)
        with patch.object(q,'prepare'),patch.object(q,'endpoint',side_effect=RuntimeError('stand-in')) as fn,patch('builtins.print'):
            with self.assertRaises(SystemExit):batch.run(args,self.version)
        self.assertEqual(fn.call_count,11)
        self.assertEqual(p.read(batch.ROOT/'status.json')['state'],'PARTIAL')

    def test_failed_push_is_recoverable(self):
        self.fake_inputs()
        with patch.object(sync,'sync',side_effect=[subprocess.TimeoutExpired('git',60),'123']),patch('builtins.print'):
            self.assertEqual(batch.publish_progress(self.version,{},[],True,'test'),(0,False))
            self.assertEqual(batch.publish_progress(self.version,{},[],True,'retry'),(0,True))
        self.assertTrue(p.read(batch.ROOT/'batch-progress.json')['synced'])

    def test_git_allowlist(self):
        # Actual Git operations, sent only to a temporary bare repository.
        repo=self.tmp/'repo'
        remote=self.tmp/'dest.git'
        def git(*args):
            return subprocess.run(['git',*args],cwd=self.tmp,check=True,capture_output=True,text=True).stdout
        git('init','--bare',str(remote))
        git('init','-b',sync.BRANCH,str(repo))
        git('-C',str(repo),'config','user.name','Test worker')
        git('-C',str(repo),'config','user.email','test@example.invalid')
        git('-C',str(repo),'remote','add','origin',str(remote))
        file=repo/'aligned30_results/seed42/BATCH.md'
        file.parent.mkdir(parents=True)
        file.write_text('progress')
        private=repo/'last.pt'
        private.write_text('test')
        git('-C',str(repo),'add','last.pt')
        with patch.object(sync,'REPO',repo):
            with self.assertRaises(ValueError):sync.validate()
            with patch.object(sync,'REMOTES',{str(remote)}):
                with self.assertRaises(ValueError):sync.sync([private],'skip')
                sync.sync([file],'test')
                sync.sync([file],'repeat')
        self.assertEqual(git('--git-dir',str(remote),'ls-tree','-r','--name-only',sync.BRANCH).strip(),
                         'aligned30_results/seed42/BATCH.md')
