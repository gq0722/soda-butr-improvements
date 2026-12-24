"""No network calls or GPU jobs. The only real dataset inputs here are repository labels."""
import io
import subprocess
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image
import torch

from soda_formal.data import boxes_for
from . import run,report
from .budget import reserve_seconds,more,lr_scale
from .data import split_ids,rows,positive,train_steps,crop,plan,count,stream
from .engine import Runner,load_ema,infer,select,detection_rows,save,read
from .model import ARMS,center_maps,seam_distance,group_rank,build


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.targets = [
            dict(boxes=torch.tensor([[.3,.3,.02,.016],[.4,.5,.05,.02]]),
                 labels=torch.tensor([1,3]),original_area=torch.tensor([80,220]),
                 visible=torch.tensor([[1,1,1,1],[1,1,1,0]])),
            dict(boxes=torch.empty(0,4),labels=torch.empty(0,dtype=torch.long),
                 original_area=torch.empty(0,dtype=torch.long),visible=torch.empty(0,4))]

    def test_all_real_training_labels(self):
        sizes,tr,va = split_ids(run.LABELS)
        data = {}
        with zipfile.ZipFile(run.LABELS) as z:
            self.assertEqual(sum(len(z.read('labels/val/'+n+'.txt').splitlines()) for n in va),56050)
            for n in tr:
                w,h = sizes[n]
                b,c = boxes_for(z.read('labels/train/'+n+'.txt'),w,h)
                data[n] = (w,h,b,c,rows(w,h),None)
        # Cover the bucket arithmetic against the entire real training split.
        empty = pos = 0
        for n,(w,h,b,c,coords,_) in data.items():
            hit = positive(b,coords)
            self.assertTrue(hit.any())
            buckets = [-1 if ok else k for ok,k in zip(hit,(empty+np.cumsum(~hit)-1)%8)]
            data[n] = (w,h,b,c,coords,buckets)
            pos += int(hit.sum())
            empty += int((~hit).sum())
        self.assertEqual((pos,empty),(57789,211554))
        for e in (1,2,3,4,9,10):
            blocks = plan(data,tr,e)
            self.assertEqual(count(blocks),16*train_steps(e))
            self.assertEqual(set(n for _,ts in blocks for n,_,_ in ts),set(tr))
        self.assertEqual(sum(len(data[n][3]) for n in tr),134301)

    def test_stream_flip_skip_and_clip(self):
        raw = io.BytesIO()
        im = Image.new('RGB',(1000,800),'red')
        im.save(raw,format='JPEG')
        z = self.root/'images.zip'
        b,c = np.array([[195,30,208,40]]),np.array([2])
        d = (1000,800,b,c,[(0,0),(200,0)],[-1,-1])
        data = {str(i):d for i in range(10)}
        with zipfile.ZipFile(z,'w') as a:
            for n in data:
                a.writestr(n+'.jpg',raw.getvalue())
        _,f,t = crop(im,d,200,0,True)
        self.assertEqual(f.tolist(),[False,True,False,False])
        self.assertEqual(t['visible'][0].tolist(),[1,0,1,1])
        self.assertEqual(t['original_area'].item(),130)
        self.assertAlmostEqual(t['boxes'][0,0].item(),.995,5)
        blocks = plan(data,list(data),1)
        def get(skip):
            return [(m,f.tolist()) for _,f,_,m in stream(data,z,blocks,1,16,3,skip,False)]
        reference = get(0)
        self.assertEqual(reference[1:],get(16))
        self.assertEqual([],get(32))
        # One whole group plus a partial group before the checkpoint.
        blocks = [b for _ in range(3) for b in blocks]
        reference = get(0)
        for n in (16,32,48,64,80):
            self.assertEqual(reference[n//16:],get(n))
        self.assertEqual(count(plan(data,list(data),0)),20)

    def test_context_targets(self):
        y,t = center_maps(self.targets,20,20,'cpu')
        self.assertEqual(int((y==1).sum()),1)
        self.assertEqual(int((y==2).sum()),1)
        self.assertEqual(int((t==1).sum()),1)
        y,_ = center_maps(self.targets,1,1,'cpu')
        self.assertEqual(int(y[0,0,0]),-100)
        d = seam_distance(torch.tensor([[0,0,0,0],[1,0,0,0]]),4,4)
        self.assertEqual(d[0].min().item(),1)
        self.assertEqual(d[1,0,0,0].item(),.125)

    def test_identity_and_query_priority(self):
        a,_,_ = build('BUTR',None,'cpu')
        b,_,_ = build('FUSION',None,'cpu')
        a.eval()
        b.eval()
        b.strength = 0.
        im,f = torch.rand(2,3,96,96),torch.ones(2,4)
        with torch.no_grad():
            pa,pb = a(im,f)[0],b(im,f)[0]
        for name in ('pred_logits','pred_boxes'):
            torch.testing.assert_close(pa[name],pb[name],rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters()),42538)
        dec = b.decoder
        dec.hint = torch.tensor([[[[1.,.2]]]])
        dec.strength = .65
        logits = torch.tensor([[[.1],[.2],[.4],[3.]]])
        anchors = torch.zeros(1,4,4)
        anchors[:,3,0] = torch.inf
        m,s,_ = dec._select_topk(torch.arange(4).view(1,4,1),logits,anchors,2)
        self.assertEqual(m.flatten().tolist(),[0,2])
        torch.testing.assert_close(s,logits[:,[0,2]])

    def test_gradients_checkpoint_ema(self):
        a = Runner('FUSION',None,'cpu')
        pack = (torch.randint(0,255,(16,3,64,64),dtype=torch.uint8),
                torch.ones(16,4,dtype=torch.bool),self.targets*8,[None]*16)
        values,_ = a.update(pack,8)
        self.assertGreater(values['rank'],0)
        self.assertGreater(values['cut'],0)
        self.assertGreater(a.model.context.gain.grad.abs().item(),0)
        p = self.root/'sample.pt'
        a.checkpoint(p,'experiment',1)
        x = torch.rand(4)
        self.assertEqual(a.restore(p,'experiment'),1)
        torch.testing.assert_close(x,torch.rand(4))
        with self.assertRaises(ValueError):
            a.restore(p,'different')
        m = load_ema('FUSION',p,'experiment',None,'cpu')
        self.assertTrue(torch.isfinite(infer(m,pack,'cpu')).all())
        zero = group_rank(dict(aux_outputs=[],pred_logits=torch.zeros(1)),[self.targets[1]])
        self.assertEqual(zero.item(),0.)

    def test_image_mapping(self):
        raw = torch.tensor([[0.,1.,12.,20.,.5,3.],[2.,0.,12.,14.,.01,1.]])
        d = detection_rows(raw,('n',200,0),{'n':(205,800)})
        self.assertEqual(d[0].tolist(),[200.,1.,205.,20.,.5,3.])
        p = self.root/'shard.pt'
        save(p,{'n':[d]})
        torch.testing.assert_close(read(p)['n'][0],d)

    def test_budget(self):
        rows = [dict(arm=a,ok=(m<16 or a=='BUTR'),micro=m,step_s=3/m,eval_s_per_tile=.01)
                for a in ARMS for m in (4,8,16)]
        self.assertEqual(select(rows),8)
        self.assertEqual(reserve_seconds(rows[2:4],100000),7200)
        self.assertEqual(more(4000,7200,{'x':1.},1),0)
        self.assertGreater(more(35*3600,7200,{'x':1.},0),1)
        self.assertEqual(lr_scale(4,.45),.45)

    def test_paired_retry_and_stop(self):
        calls = []
        def one(s,arm,e,*args):
            m = s['plan'][str(e)]['micro']
            calls.append((arm,e,m))
            if arm=='FUSION' and m==8:
                raise torch.cuda.OutOfMemoryError()
            if arm=='FUSION' and e==2:
                raise run.EvaluateNow()
            return dict(arm=arm,epoch=e,micro=m,step_s=1.,updates=100,peak_MiB=1)
        s = dict(completed=0,deadline=time.time()+1e5,reserve=7200,plan={},events=[],runs=[],
                 calibration=dict(micro=8,probes=[dict(arm=a,micro=8,ok=True,step_s=.5) for a in ARMS]))
        with patch.object(run,'STATE',self.root/'state.json'),patch.object(run,'RUN',self.root), \
             patch.object(run,'train_one',one),patch.object(report,'OUT',self.root/'out'):
            run.train(s,None,None,1,False)
            self.assertEqual(run.state()['deadline'],s['deadline'])
        self.assertEqual(s['final_epoch'],1)
        self.assertEqual(s['selected'],4)
        self.assertEqual(calls[:4],[('BUTR',1,8),('FUSION',1,8),('BUTR',1,4),('FUSION',1,4)])
        self.assertEqual(len(s['runs']),3)
        self.assertIn('MATCHED_EVAL',(self.root/'out/README.md').read_text(encoding='utf8'))

    def test_seeded_real_label_stream(self):
        from .data import prefetched
        from contextlib import closing
        sizes,tr,_ = split_ids(run.LABELS)
        with zipfile.ZipFile(run.LABELS) as z:
            n = tr[0]
            w,h = sizes[n]
            b,c = boxes_for(z.read('labels/train/'+n+'.txt'),w,h)
        coords = rows(w,h)
        data = {n:(w,h,b,c,coords,[-1]*len(coords))}
        raw = io.BytesIO()
        Image.new('RGB',(w,h)).save(raw,format='JPEG')
        z = self.root/'Images.zip'
        with zipfile.ZipFile(z,'w') as f:
            f.writestr(n+'.jpg',raw.getvalue())
        blocks = plan(data,[n],1)
        with closing(prefetched(stream(data,z,blocks,1,16,2,pin=False))) as src:
            batches = list(src)
        self.assertEqual(len(batches)*16,count(blocks))
        self.assertGreater(sum(len(t['labels']) for x,f,ts,names in batches for t in ts),0)

    def test_local_git_roundtrip(self):
        project = self.root/'project'
        remote = self.root/'results.git'
        project.mkdir()
        def git(*args):
            return subprocess.check_output(['git',*args],cwd=project,text=True,stderr=subprocess.PIPE).strip()
        git('init','-b',report.BRANCH)
        git('init','--bare',str(remote))
        git('config','user.name','local test')
        git('config','user.email','local@example.invalid')
        git('remote','add','origin',str(remote))
        (project/'private.pt').write_bytes(b'private')
        git('add','private.pt')
        scores = {arm+'-A':dict(AP=10.,APeS=5.,AP50=22.,AP75=6.) for arm in ARMS}
        s = dict(phase='DONE_A_ONLY',completed=1,scores=scores)
        with patch.object(report,'OUT',project/'full35_results'),patch.object(report,'REPO',project), \
             patch.object(report,'REMOTES',{str(remote)}):
            self.assertTrue(report.publish(s,True))
            self.assertTrue(report.publish(s,True))
            sha = git('rev-parse','HEAD')
            self.assertEqual(git('rev-list','--count',sha),'1')
            self.assertEqual(git('ls-remote','origin','refs/heads/'+report.BRANCH).split()[0],sha)
            self.assertEqual(git('ls-tree','-r','--name-only',sha).splitlines(),
                             ['full35_results/README.md','full35_results/summary.json'])

    def test_results_allowlist(self):
        s = dict(phase='DONE',completed=1,scores={},private='test-only')
        with patch.object(report,'OUT',self.root/'out'),patch.object(report,'REPO',self.root), \
             patch.object(report,'git',return_value='wrong'):
            with self.assertRaises(ValueError):
                report.publish(s,True)
            self.assertTrue(report.publish(s,False))
            self.assertNotIn('private',json.loads((self.root/'out/summary.json').read_text()))
