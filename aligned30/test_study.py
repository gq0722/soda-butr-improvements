"""Does not start a training queue or require an external dataset."""
import unittest
from copy import deepcopy
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np
import torch
import zipfile
from .paired import events,ap,ground_truth
from .protocol import FORMAT,read,check,code,OLD,data,STEPS,pack,legacy
from .models import EmptyPair,detr
from soda_formal.data import Tiles,boxes_for
from soda_formal.train import LABELS,write_json,save,restore


class Tests(unittest.TestCase):
    def test_labels(self):
        sizes,tr,va=data()
        ds=Tiles(None,None,sizes,tr)
        gt=ground_truth()
        self.assertEqual(len(gt['images']),512)
        self.assertEqual(len(gt['annotations']),5554)
        self.assertEqual(sum(s['area']<=144 for s in gt['annotations']),510)
        self.assertEqual(len(ds),72760)
        occupied=[]
        prev=None
        with zipfile.ZipFile(LABELS) as z:
            for n,x,y in ds.rows:
                if prev!=n:
                    b,_=boxes_for(z.read(f'labels/train/{n}.txt'),*sizes[n])
                    prev=n
                t=(b-[x,y,x,y]).clip(0,800)
                occupied.append(((t[:,2:]>t[:,:2]).all(1)).any())
        self.assertEqual(occupied.count(False),57328)
        ordered=np.array(occupied)[ds.order(42)]
        self.assertEqual(len(ordered),STEPS*16)
        self.assertEqual((~ordered.reshape(-1,2).any(1)).sum(),22680)

    def test_stats(self):
        gt=dict(images=[dict(id=i,width=100,height=100) for i in range(1,4)],
                annotations=[dict(id=i,image_id=i,category_id=1,bbox=[1,1,8,8],area=64,iscrowd=0) for i in range(1,4)],
                categories=[dict(id=1,name='a')],info={})
        det=[dict(image_id=i,category_id=1,bbox=[1,1,8,8],score=.8) for i in (1,2)]
        det.append(dict(image_id=3,category_id=1,bbox=[50,50,8,8],score=.95))
        diag={}
        for cats in events(gt,det,diag):
            self.assertAlmostEqual(ap(cats,np.ones(3,dtype=int)),100*67/101*2/3)
            self.assertAlmostEqual(ap(cats,np.array([2,1,0])),100)
            self.assertAlmostEqual(ap(cats,np.array([0,0,3])),0)
        self.assertAlmostEqual(diag["fp_per_image_iou50_at_025"],1/3)
        self.assertAlmostEqual(diag["tiny_recall50_at_025"],200/3)
        for cats in events(gt,[]):self.assertEqual(ap(cats,np.ones(3,dtype=int)),0)

    def test_queue(self):
        import sys,contextlib
        from types import SimpleNamespace
        with contextlib.ExitStack() as ctx:
            if sys.platform=='win32':ctx.enter_context(patch.dict(sys.modules,{'fcntl':SimpleNamespace()}))
            from . import queue as q
            root=Path(ctx.enter_context(tempfile.TemporaryDirectory()))
            run=root/'aligned30/seed42/Q300'
            dest=root/'out.json'
            row=read(OLD/'G0.json')
            row['config'].update(mode='Q300',code='test',protocol=FORMAT)
            def fake(*args,**kwargs):
                p=run/'e1'/'done.json'
                p.parent.mkdir()
                write_json(p,row)
                return SimpleNamespace(pid=0,wait=lambda:0)
            for cm in [patch.object(q,'WORK',root),patch.object(q,'status'),patch.object(q,'code',return_value='test'),
                        patch.object(q,'directory',return_value=run),patch.object(q,'result',return_value=dest),
                        patch.object(q,'ready'),patch.object(q.subprocess,'Popen',side_effect=fake)]:
                ctx.enter_context(cm)
            q.endpoint('Q300',42,1,'test')
            q.endpoint('Q300',42,1,'test')
            self.assertEqual(q.subprocess.Popen.call_count,1)
            self.assertEqual(row,read(dest))

    def test_protocol(self):
        row=read(OLD/'G0.json')
        v=code()
        check(row,'G0',42,1,v)
        for k,bad in [('seed',41),('total',4549),('manifest','other'),('pretraining','x'),('effective',8)]:
            wrong=deepcopy(row)
            wrong['config'][k]=bad
            with self.assertRaises(ValueError):check(wrong,'G0',42,1,v)
        with tempfile.TemporaryDirectory() as tmp,patch('aligned30.protocol.WORK',Path(tmp)):
            dr=Path(tmp)/'runs'/'screen_G0_s42'
            dr.mkdir(parents=True)
            cfg=dict(row['config'],engineering_only=False,validation=512,eval_tiles=11136)
            scores=dict(row['metrics'],images=512,tiles=11136,group='A')
            write_json(dr/'done.json',dict(config=cfg,step=4548,result=scores))
            _,verified,_=legacy('G0',v)
            self.assertEqual(verified,cfg)
            m=torch.nn.Linear(2,2)
            opt=torch.optim.AdamW(m.parameters())
            m(torch.ones(1,2)).sum().backward()
            opt.step()
            save(dr/'last.pt',m,opt,cfg,4548,'cpu')
            self.assertEqual(restore(dr/'last.pt',m,opt,verified,'cpu'),4548)

    def test_empty_only(self):
        fn=EmptyPair(lambda p,t:dict(loss_vfl=4,loss_vfl_aux_0=8,loss_bbox=1))
        e=dict(labels=[])
        self.assertEqual(fn(None,[e,e]),dict(loss_vfl=1,loss_vfl_aux_0=2,loss_bbox=1))
        self.assertEqual(fn(None,[e,dict(labels=[0])])['loss_vfl'],4)

    def test_weights(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        ref=detr('G0',None).state_dict()
        for mode in ('BUTR','Q300','BG25','G1','G2','G3o'):
            torch.manual_seed(42)
            model=detr(mode,None)
            new=model.state_dict()
            self.assertTrue(all(torch.equal(t,new[key]) for key,t in ref.items()))
            if mode=='Q300':self.assertEqual(model.decoder.num_queries,300)


if __name__=='__main__':unittest.main()
