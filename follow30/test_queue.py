"""CPU, label checks, synthetic model steps and a temporary local Git remote."""
import contextlib
import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from . import stats,protocol as p,report,run,worker
from .models import BASE,build,model_for,Ranked
from aligned30.models import training
from aligned30 import sync
from aligned30.checkpoints import snapshot
from soda_formal.guard import Guard
from soda_formal.train import write_json,save,restore,optimize


def fake_samples(obj,nominal=None):
    values = nominal if nominal is not None else obj['metrics']
    return dict(nominal=values,samples={k:[values[k]]*1000 for k in p.FIELDS},diagnostic={})


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.v = p.version()

    def setUp(self):
        ctx = contextlib.ExitStack()
        self.addCleanup(ctx.close)
        self.ctx = ctx
        self.tmp = Path(ctx.enter_context(tempfile.TemporaryDirectory()))
        ctx.enter_context(patch.object(p,'ROOT',self.tmp))
        ctx.enter_context(patch.object(p,'OUT',self.tmp/'out'))
        ctx.enter_context(patch.object(run,'STATE',self.tmp/'state.json'))
        ctx.enter_context(patch.object(run,'WORK',self.tmp))
        self.s = run.initial(self.v)

    def test_references_and_schedule(self):
        self.assertEqual(len(p.HISTORY),9)
        self.assertEqual(len(p.REQUIRED),8)
        self.assertEqual(len(p.EXTRA),5)
        self.assertAlmostEqual(p.history('BUTR')['metrics']['AP'],16.678,3)
        self.assertEqual([len(v) for v in p.prev.data()[1:]],[3344,512])
        self.assertEqual(len(list(p.stages(dict(candidate='G1Rank',parent='G1')))),8)

    def test_query_hint_and_init(self):
        for name,other in zip(BASE,['G1','G1','G2','BUTR']):
            torch.manual_seed(42)
            base = model_for(other,None)
            torch.manual_seed(42)
            m = model_for(name,None)
            state = m.state_dict()
            for k,t in base.state_dict().items():
                self.assertTrue(torch.equal(t,state[k]),k)
            if name=='G1Q300':
                self.assertEqual(m.decoder.num_queries,300)
            if name=='G1Rank':
                dec = m.decoder
                self.assertIsInstance(dec,Ranked)
                dec.hint = torch.tensor([[[.65,.6]]])
                logits = torch.tensor([[[.2],[.1],[.5],[.4]]])
                anchors = torch.zeros(1,4,4)
                anchors[:,1,0] = torch.inf
                mem,raw,_ = dec._select_topk(torch.arange(4).view(1,4,1),logits,anchors,2)
                self.assertEqual(mem.flatten().tolist(),[0,2])
                torch.testing.assert_close(raw,logits[:,[0,2]])
            del state,m,base

    def test_model_steps(self):
        x = torch.randint(0,255,(2,3,96,96),dtype=torch.uint8)
        flags = torch.ones(2,4,dtype=torch.bool)
        targets = [dict(boxes=torch.tensor([[.4,.5,.05,.02]]),labels=torch.tensor([3]),
                        original_area=torch.tensor([110]),visible=torch.tensor([[1.,1.,1.,0.]])),
                   dict(boxes=torch.empty(0,4),labels=torch.empty(0,dtype=torch.long),
                        original_area=torch.empty(0,dtype=torch.long),visible=torch.empty(0,4))]
        for m in BASE:
            net,loss,opt = build(m,None,'cpu')
            training(net)
            obj = optimize(net,opt,loss,(x,flags,targets,None),'cpu',Guard(False,2),1)
            self.assertTrue(np.isfinite(obj))
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if m=='G1Edge':
                self.assertIsNotNone(net.edge.beta.grad)
            if m=='G1Rank':
                self.assertIsNotNone(net.router.scale.weight.grad)
            opt.step()
            net.eval()
            with torch.no_grad():
                pred = net(x.float()/255,flags)[0]['pred_boxes']
            if m=='BUTRG1':
                self.assertTrue(250<=pred.shape[1]<=500)
            else:
                self.assertEqual(pred.shape[1],300 if m=='G1Q300' else 600)
            self.assertTrue(torch.isfinite(pred).all())
            del net,loss,opt

    def test_bootstrap_math(self):
        org = p.history('G1')
        a,b = fake_samples(org),fake_samples(org)
        a['samples']['APeS'][-34:] = [None]*34
        out = stats.contrast({'a':a,'b':b},{'a':1,'b':-1})
        self.assertEqual(out['APeS']['valid'],966)
        self.assertEqual(out['AP']['interval95'],[0.,0.])
        a['samples']['APeS'][0:60] = [None]*60
        with self.assertRaises(ValueError):
            stats.contrast({'a':a,'b':b},{'a':1,'b':-1})

    def test_checkpoint_and_wrong_replay(self):
        row = p.history('G0')
        cfg = {k:v for k,v in row['config'].items() if k!='total'}
        m = torch.nn.Linear(2,1)
        opt = torch.optim.AdamW(m.parameters())
        m(torch.ones(1,2)).sum().backward()
        opt.step()
        last = self.tmp/'last.pt'
        save(last,m,opt,cfg,4548,'cpu')
        fixed = snapshot(last,1)
        save(last,m,opt,cfg,22740,'cpu')
        self.assertEqual(restore(fixed,m,opt,cfg,'cpu'),4548)
        with patch.object(p.prev,'directory',return_value=self.tmp),patch.object(worker,'model_for',return_value=m):
            self.assertIs(worker.reload_for_eval(42,'G0',row),m)
            save(last,m,opt,cfg,13644,'cpu')
            with self.assertRaises(FileNotFoundError):
                worker.reload_for_eval(42,'G0',row)

    def test_selection_priority_and_negative_fallback(self):
        d = {m:dict(metrics=dict(AP=10.,APeS=5.)) for m in set(BASE)|set(BASE.values())}
        d['G1Rank']['metrics'].update(AP=12.,APeS=4.9)
        d['BUTRG1']['metrics'].update(AP=10.1)
        self.assertEqual(p.select(d)['candidate'],'BUTRG1')
        d['BUTRG1']['metrics'].update(AP=9.)
        self.assertEqual(p.select(d)['candidate'],'G1Rank')
        self.assertFalse(p.select(d)['nonregressing'])

    def test_p0_blocks_on_mismatch(self):
        plan = run.Schedule(self.s,False)
        with patch.object(stats,'load',side_effect=ValueError('bad source')),patch.object(plan,'gpu') as gpu:
            stats.path(42,'G2').parent.mkdir(parents=True)
            stats.path(42,'G2').touch()
            with self.assertRaises(ValueError):
                plan.run()
            gpu.assert_not_called()
        self.assertFalse(self.s.get('p0_verified'))

    def test_recover_once(self):
        plan = run.Schedule(self.s,False)
        with patch.object(plan,'gpu') as gpu,patch.object(stats,'load',return_value=fake_samples(p.history('G1'))), \
             patch.object(run.subprocess,'run',side_effect=[subprocess.CompletedProcess([],85),subprocess.CompletedProcess([],0)]):
            plan.bootstrap(42,'G1')
            gpu.assert_called_once_with(42,'G1',5,replay=True)

    def test_full_simulation_resume(self):
        calls = []
        def bootstrap(plan,seed,m):
            v = fake_samples(p.reference(seed,m,plan.v))
            plan.cache[seed,m] = v
            return v
        def gpu(plan,seed,m,e,replay=False):
            self.assertTrue(plan.s.get('p0_verified'))
            plan.verified = True
            calls.append((seed,m,e))
            row = copy.deepcopy(p.history('G1'))
            row['config'] = dict(p.config(m,seed,self.v,123),total=e*p.prev.STEPS)
            row['metrics']['AP'] += .2 if m=='G1Q300' else 0
            path = p.folder(seed,m)/f'e{e}'
            path.mkdir(parents=True,exist_ok=True)
            write_json(path/'done.json',row)
            snap = worker.checkpoint(seed,m,e)
            snap.parent.mkdir(exist_ok=True)
            snap.touch()
            if len(calls)==6:
                raise run.PauseRun()
        read = p.prev.read
        def reader(path):
            if path.name=='paired_G2_G1.json':
                return stats.contrast({m:fake_samples(p.history(m)) for m in ('G2','G1')},{'G2':1,'G1':-1})
            return read(path)
        with patch.object(run.Schedule,'bootstrap',bootstrap),patch.object(run.Schedule,'gpu',gpu), \
             patch.object(p.prev,'read',reader),patch('builtins.print'):
            with self.assertRaises(run.PauseRun):
                run.Schedule(self.s,False).run()
            state = read(run.STATE)
            run.Schedule(state,False).run()
            self.assertEqual(len(calls),40)
            self.assertEqual(len(set(calls)),40)
            self.assertEqual(len(state['models']),40)
            self.assertEqual(len(state['comparisons']),23)
            self.assertEqual(state['phase'],'DONE')
            run.Schedule(read(run.STATE),False).run()
            self.assertEqual(len(calls),40)
            self.assertEqual(p.prev.read(p.OUT/'summary.json')['phase'],'DONE')
            self.assertIn('40/40',(p.OUT/'README.md').read_text(encoding='utf8'))

    def test_git_publish(self):
        repo = self.tmp/'repo'
        remote = self.tmp/'project.git'
        def git(*args):
            return subprocess.run(['git',*args],cwd=self.tmp,check=True,capture_output=True,text=True).stdout
        git('init','--bare',str(remote))
        git('init','-b',report.BRANCH,str(repo))
        git('-C',str(repo),'config','user.name','Test')
        git('-C',str(repo),'config','user.email','test@example.invalid')
        git('-C',str(repo),'remote','add','origin',str(remote))
        (repo/'private.pt').write_text('do not publish')
        git('-C',str(repo),'add','private.pt')
        with patch.object(p,'REPO',repo),patch.object(p,'OUT',repo/'follow30_results'),patch.object(sync,'REPO',repo):
            with self.assertRaises(ValueError):
                report.publish(self.s,True)
            with patch.object(report,'REMOTES',{str(remote)}):
                self.assertTrue(report.publish(self.s,True))
                self.assertTrue(report.publish(self.s,True))
        paths = git('--git-dir',str(remote),'ls-tree','-r','--name-only',report.BRANCH)
        self.assertEqual(paths.splitlines(),['follow30_results/README.md','follow30_results/summary.json'])
