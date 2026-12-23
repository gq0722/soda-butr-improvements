"""Local-only regression using synthetic files. Does not use GPU, network or real results."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from . import assets,report


class WorkerTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)

    def test_resume_and_reject_nonrange(self):
        p=self.root/'Images.zip'
        part=p.with_suffix('.zip.part')
        part.write_bytes(b'ab')
        with patch.object(assets,'ROOT',self.root),patch.object(assets.requests,'get') as get, \
             patch.object(assets.shutil,'disk_usage',return_value=SimpleNamespace(free=100*2**30)):
            r=get.return_value.__enter__.return_value
            r.status_code=200
            r.headers={}
            with self.assertRaises(ValueError):assets.fetch(p,'test','no',4,lambda:None)
            self.assertEqual(part.read_bytes(),b'ab')
            r.status_code=206
            r.headers={'Content-Range':'bytes 2-3/4'}
            r.iter_content.return_value=[b'cd']
            assets.fetch(p,'test',hashlib.sha256(b'abcd').hexdigest(),4,lambda:None)
            self.assertEqual(p.read_bytes(),b'abcd')
            self.assertFalse(part.exists())

    def test_report(self):
        dest=self.root/'out'
        folder=self.root/'runs/screen_G0_s42'
        folder.mkdir(parents=True)
        cfg=dict(stage='screen',mode='G0',seed=42,train=3344,tiles=72760,effective=16,engineering_only=False,
                 total=4548,manifest='test',code='test',torch='test',pretraining='test',local_path='omit')
        r=dict(images=512,tiles=11136,group='A',AP=0,AP50=0,AP75=0,APeS=0,classes=[None]*9)
        doc=dict(config=cfg,step=4548,result=r)
        done=folder/'done.json'
        done.write_text(json.dumps(doc))
        self.assertEqual(report.export(self.root,dest,42),['G0'])
        self.assertNotIn('local_path',(dest/'G0.json').read_text())
        r['AP']=1
        done.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):report.export(self.root,dest,42)
        doc['step']=1
        done.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):report.export(self.root,dest,42)

    def test_queue(self):
        import contextlib
        with contextlib.ExitStack() as stack:
            if sys.platform=='win32':
                stack.enter_context(patch.dict(sys.modules,{'fcntl':SimpleNamespace()}))
            from . import queue as q
            folder=self.root/'runs/screen_H11_s42'
            folder.mkdir(parents=True)
            calls=[]
            rc=iter([75,84,82,0])
            def fake_launch(cmd,**kw):
                self.assertEqual(cmd[cmd.index('--seed')+1],'42')
                calls.append(int(cmd[-1]))
                code=next(rc)
                if not code:
                    cfg=dict(stage='screen',mode='H11',total=4548,seed=42)
                    (folder/'done.json').write_text(json.dumps(dict(config=cfg,step=4548)))
                return SimpleNamespace(pid=-1,wait=lambda:code)
            for ctx in [patch.object(q,'WORK',self.root),patch.object(q.time,'sleep'),
                        patch.object(q,'log'),patch.object(q.subprocess,'Popen',side_effect=fake_launch),
                        patch.object(q,'sample',side_effect=[(5800,100,[],None)]*2+[(22000,5,[],None)]*24)]:
                stack.enter_context(ctx)
            q.launch('screen','H11')
            q.launch('screen','H11')
            self.assertEqual(calls,[8,8,4,2])


if __name__=='__main__':unittest.main()
