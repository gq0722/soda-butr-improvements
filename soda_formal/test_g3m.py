import json
import tempfile
import unittest
from pathlib import Path
import torch
from .g3m import compare, check_reference
from unittest.mock import patch
from .model import Detector,MODES
from .routing import DetailRouter


class TestG3m(unittest.TestCase):
    def test_matched_parameters(self):
        self.assertIn('G3m',MODES)
        torch.manual_seed(42)
        ref=Detector('G3o')
        torch.manual_seed(42)
        ctrl=Detector('G3m')
        self.assertEqual(ctrl.router.mode,'G3m')
        self.assertIsNone(ctrl.edge)
        a,b=ref.state_dict(),ctrl.state_dict()
        self.assertEqual(set(a),set(b))
        self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))

    def test_only_scale_map_is_pooled(self):
        ref=DetailRouter('G3o',1)
        ctrl=DetailRouter('G3m',1)
        with torch.no_grad():
            ref.guide.weight.fill_(1)
            ref.scale.weight.zero_()
            ref.scale.bias.zero_()
            ref.scale.weight[1].fill_(1)
            ref.tiny_gain.fill_(-.4)
        ctrl.load_state_dict(ref.state_dict())
        x=torch.arange(32,dtype=torch.float).reshape(2,1,4,4)/4-4
        coarse=torch.tensor([[[[1.,2.],[3.,4.]]]]).repeat(2,1,1,1)
        feats=[x,x,x,coarse]
        original,s=ref(feats)
        averaged,t=ctrl(feats)
        torch.testing.assert_close(s,t)
        q=s.detach().softmax(1)[:,1:2].mean((2,3),keepdim=True)
        self.assertGreater(float(q[1]-q[0]),.1)
        guide=torch.nn.functional.interpolate(coarse,size=(4,4),mode='bilinear',align_corners=False).tanh()
        residual=x-torch.nn.functional.avg_pool2d(x,3,1,1,count_include_pad=False)
        wanted=x+.5*((1-q)*guide+q*ref.tiny_gain.tanh())*residual
        torch.testing.assert_close(averaged[0],wanted)
        self.assertFalse(torch.allclose(original[0],averaged[0]))
        averaged[0].square().mean().backward()
        self.assertIsNone(ctrl.scale.weight.grad)
        self.assertGreater(float(ctrl.tiny_gain.grad.abs()),0)

    def test_reference(self):
        with tempfile.TemporaryDirectory() as d:
            work=Path(d)
            dest=Path(__file__).resolve().parents[1]/'screen30_results'/'seed42'
            with self.assertRaises(RuntimeError):check_reference(work,dest)
            for m in ('G0','G3v','G3o','H11'):
                ref=json.loads((dest/(m+'.json')).read_text())
                info=dict(config=dict(ref['config'],engineering_only=False),result=ref['metrics'],step=4548)
                source=work/'runs'/f'screen_{m}_s42'/'done.json'
                source.parent.mkdir(parents=True)
                source.write_text(json.dumps(info))
            with patch.object(torch,'__version__',ref['config']['torch']):
                check_reference(work,dest)
                info['step']-=1
                source.write_text(json.dumps(info))
                with self.assertRaises(ValueError):check_reference(work,dest)

    @patch('builtins.print')
    def test_delta(self,_print):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            src=Path(__file__).resolve().parents[1]/'screen30_results'/'seed42'
            for name in ('G3o','G0'):
                (dest/(name+'.json')).write_bytes((src/(name+'.json')).read_bytes())
            obj=json.loads((dest/'G3o.json').read_text())
            obj['config']['mode']='G3m'
            obj['metrics']['APeS']-=.25
            p=dest/'G3m.json'
            p.write_text(json.dumps(obj))
            self.assertEqual(compare(dest)['delta']['G3o-G3m']['APeS'],.25)
            obj['config']['seed']=41
            p.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):compare(dest)
