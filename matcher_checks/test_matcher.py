"""Regression coverage for image/level isolation, CPU, CUDA and criterion gradients."""
import unittest
from unittest.mock import patch

import torch
from src.zoo.models.box_ops import generalized_box_iou
from .reference import Dense, HungarianMatcher, WEIGHTS, fixture, reference_giou


def require_same(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=0, equal_nan=True)


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_giou_forward_and_backward(self):
        for shape in ((8, 4), (0, 4)):
            boxes = torch.rand(shape).requires_grad_()
            a = torch.cat((boxes[:, :2], boxes[:, :2]+boxes[:, 2:]), dim=1)
            b = torch.tensor([[.1, .2, .3, .4], [.4, .3, .8, .9]])
            new, old = generalized_box_iou(a, b), reference_giou(a, b)
            require_same(new, old)
            require_same(torch.autograd.grad(new.sum(), boxes, retain_graph=True),
                         torch.autograd.grad(old.sum(), boxes))
            batched = generalized_box_iou(torch.stack([a, a]), b[:, None, :])
            require_same(batched.squeeze(-1), old.T)

    def check_cases(self, device, amp):
        with torch.autocast('cuda', enabled=amp, dtype=torch.bfloat16):
            for focal in (True, False):
                old, new = (cls(WEIGHTS, use_focal_loss=focal) for cls in (Dense, HungarianMatcher))
                for sizes, q in (([0, 0], 13), ([1], 1), ([3, 0, 4, 0], 11), ([2, 7, 0], 3),
                                 ([0, 3, 0, 0, 15, 6, 2, 0], 500), ([1, 3, 2], 600)):
                    pred, gt = fixture(sizes, q, device)
                    if amp:
                        pred['pred_logits'] = pred['pred_logits'].bfloat16()
                    if sum(sizes):
                        full = old.matrix(pred, gt)
                        packed = new._packed_cost(pred, gt, sizes)
                        self.assertEqual(packed.shape, (sum(sizes), q))
                        need = torch.cat([c[i] for i, c in enumerate(full.split(sizes, -1))], -1)
                        torch.testing.assert_close(packed.T, need, equal_nan=True)
                    require_same(new(pred, gt), old(pred, gt))
                    if q >= max(sizes):
                        require_same(new(pred, gt, 3), old(pred, gt, 3))
                    # Identical boxes, nonfinite scores and empty targets exercise tie handling.
                    pred['pred_boxes'].zero_()
                    pred['pred_logits'].fill_(float('nan'))
                    require_same(new(pred, gt), old(pred, gt))

    def test_cpu(self):
        self.check_cases('cpu', False)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda(self):
        self.check_cases('cuda', False)
        if torch.cuda.is_bf16_supported():
            self.check_cases('cuda', True)

    def test_layers(self):
        old, new = (cls(WEIGHTS, use_focal_loss=True) for cls in (Dense, HungarianMatcher))
        for sizes, queries, calls in (([2, 0, 8], [4, 25, 16], 1), ([0, 0], [3, 11], 0),
                                      ([128, 2, 100, 40], [500, 500], 2)):
            _, gt = fixture(sizes, 2, 'cpu')
            heads = [fixture(sizes, q, 'cpu')[0] for q in queries]
            expected = [old(h, gt)['indices'] for h in heads]
            with patch.object(new, '_packed_cost', wraps=new._packed_cost) as packed:
                require_same(new.match_layers(heads, gt), expected)
                self.assertEqual(packed.call_count, calls)
            heads[0]['pred_logits'] = heads[0]['pred_logits'].double()
            require_same(new.match_layers(heads, gt), [old(h, gt)['indices'] for h in heads])

    def check_losses(self, device):
        from aligned30.models import detr, training
        from pilot.checks import fixture as tile_fixture
        from soda_formal.base import criterion
        for mode in ('BUTR', 'G1'):
            model = detr(mode, None).to(device)
            training(model)
            x, flags, targets, _ = tile_fixture()
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            targets[1] = {k: v[:0] for k, v in targets[1].items()}
            old, new = criterion().to(device), criterion().to(device)
            old.matcher = Dense(WEIGHTS, use_focal_loss=True)
            with torch.autocast('cuda', enabled=device == 'cuda', dtype=torch.bfloat16):
                outputs = model(x.to(device).float()/255, flags.to(device), targets)[0]
                layers = [outputs, *outputs['aux_outputs'], outputs['pre_outputs'], *outputs['enc_aux_outputs']]
                require_same(new.matcher.match_layers(layers, targets),
                             [old.matcher(layer, targets)['indices'] for layer in layers])
                before = old(outputs, targets)
                after = new(outputs, targets)
            require_same(before, after)
            params = [layer[k] for layer in layers for k in ('pred_logits', 'pred_boxes')
                      if layer[k].requires_grad]
            grad_old = torch.autograd.grad(sum(before.values()), params, retain_graph=True, allow_unused=True)
            grad_new = torch.autograd.grad(sum(after.values()), params, allow_unused=True)
            self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grad_old))
            require_same(grad_new, grad_old)

    def test_loss_and_gradient(self):
        self.check_losses('cpu')

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA BF16 unavailable')
    def test_loss_and_gradient_cuda(self):
        self.check_losses('cuda')


if __name__ == '__main__':
    unittest.main()
