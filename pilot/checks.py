"""Synthetic only. No server, weights, experiment outputs or network needed."""
import tempfile
from pathlib import Path

import numpy as np
import torch

from aligned30.checkpoints import snapshot
from aligned30.protocol import data
from soda_formal.data import crop_target, collate
from soda_formal.train import IMAGES, LABELS, restore, save
from .data import matches, Views, schedule
from .engine import build, update
from .evaluate import fuse, infer
from .model import ARMS, Pilot
from .scale import supervise, ScaleField


def fixture(side=96):
    items = []
    for i in range(2):
        b = np.array([[4, 6, 16, 23], [44, 40, 61, 60]])
        t = crop_target(b, np.array([0, 4]), 1600, 800, 0, 0)
        t['boxes'] *= 800/side
        t['full_wh'] = torch.tensor([[12., 17.], [17., 20.]])
        t['source'] = torch.tensor([1, 1])
        if i:
            t['visible'][0, 0] = 0
            t['boxes'][0, 2] /= 2
        items.append((torch.randint(0, 256, (3, side, side), dtype=torch.uint8), torch.ones(4, dtype=torch.bool),
                      t, ('1', 0, 0)))
    return collate(items)


def check():
    torch.set_num_threads(2)
    torch.manual_seed(41)
    sizes, tr, va = data()
    ds = Views(IMAGES, LABELS, sizes, tr)
    blocks = ds.blocks()
    order = schedule(blocks, 43)
    assert len(order) == 72768 and len(set(order)) == 72760 and len(va) == 512
    assert sum(len(p) for p, _ in blocks) == 6780
    assert order == schedule(blocks, 43) and order != schedule(blocks, 44)
    batch = fixture()
    x, flags, ts, _ = batch
    assert matches(ts) == [(0, 2), (1, 3)]
    ts[1]['source'].fill_(2)
    assert matches(ts) == []
    ts[1]['source'].fill_(1)
    empty = [{k: v[:0] for k, v in t.items()} for t in ts]
    fields = ScaleField()([torch.randn(2, 256, d, d) for d in (24, 12, 6, 3)])
    fields.update(visibility=torch.zeros(2, 4, 24, 24), align=fields['z'])
    assert torch.isfinite(sum(supervise(fields, empty, [], 96).values()))
    dup = [{k: v[[0, 0]] for k, v in t.items()} for t in ts]
    assert supervise(fields, dup, [(0, 0)], 96)['local'].item() == 0.
    shapes = {}
    with torch.no_grad():
        for arm in ARMS:
            torch.manual_seed(42)
            net = Pilot(arm).eval()
            p, _, _ = net(x.float()/255, flags)
            shapes[arm] = sum(v.numel() for v in net.parameters())
            if arm == 'BUTR':
                expected = p
            for k in ('pred_logits', 'pred_boxes'):
                torch.testing.assert_close(p[k], expected[k], rtol=0, atol=0)
    print('initial output equality and parameter counts', shapes)
    state = build('Joint', None, 42, 'cpu')
    cfg = dict(arm='Joint', seed=42)
    sizes = {'1': [1600, 800]}
    with tempfile.TemporaryDirectory() as folder:
        last = Path(folder)/'last.pt'
        for k in range(3):
            record = update(state, batch, sizes, 2, k+499, 'cpu', 2)
        m, _, opt = state
        params = dict(m.named_parameters())
        for name in ('query.heads.0.2', 'query.heads.1.2', 'interact.out', 'interact.gate',
                     'interact.reverse.0', 'interact.reverse.1', 'field.head.1', 'edge.net.1', 'align.0'):
            grad = params[name+'.weight'].grad
            assert grad is not None and grad.abs().sum().item() > 0, name
        assert m.query.inputs is None and m.query.delta is None
        save(last, m, opt, cfg, 3, 'cpu')
        old = snapshot(last, 1)
        expected = update(state, batch, sizes, 2, 502, 'cpu', 2)
        save(last, m, opt, cfg, 4, 'cpu')
        assert restore(old, m, opt, cfg, 'cpu') == 3
        assert expected == update(state, batch, sizes, 2, 502, 'cpu', 2)
        try:
            restore(last, m, opt, {}, 'cpu')
        except ValueError:
            pass
        else:
            raise AssertionError('accepted incompatible checkpoint')
        m.eval()
        assert infer(m, batch, sizes, 'cpu').shape[-1] == 10
        assert record['links'] == 2
    rows = [torch.tensor([[670., 5., 694., 22., .8, 0., .05, .8, .5, .5]]),
            torch.tensor([[666., 5., 694., 22., .7, 0., .99, .8, .5, .5]])]
    out, num = fuse(rows, [(650, 0), (0, 0)], 1450, 800, True)
    assert num == 1 and out['A'][0]['bbox'][0] == 670 and out['L'][0]['bbox'][0] < 667
    assert fuse([torch.empty(0, 6)], [(0, 0)], 800, 800, False)[0] == {'A': [], 'S': []}
    print('PASS: manifest, pairing, empty/collision, gradients, restore/replay, inference and fusion')


if __name__ == '__main__':
    check()
