"""Offline regression tests. Use no external data, pretrained weights or updates."""
import contextlib
import copy
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

# Like the CLI, capture pycocotools before importing the model registry.
from . import run
from pilot.checks import fixture
from pilot.model import Pilot
from pilot.run import version
from pilot.scale import ScaleField, Interaction
from .readout import choose, interact, FrozenReadout, MODES
from .report import FILES
from .stats import operating_points


class Mini:
    names = ['1', '2']
    sizes = {n: (800, 800) for n in names}

    def __init__(self):
        self.batch = fixture(96)

    def __getitem__(self, i):
        x, flags, t, _ = (b[i] for b in self.batch)
        # Small synthetic image, interpreted as a normalized 800-pixel crop.
        t = dict(t, full_wh=t['full_wh']*(800/96))
        return x, flags, t, (str(i+1), 0, 0)

    def __len__(self):
        return 2


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(18)
        torch.set_num_threads(2)

    def test_width_anchor_and_ties(self):
        width = torch.tensor([8., 20., 20., 20.]).view(1, 1, 2, 2)
        f = dict(obj=torch.tensor([3., -1., -1., -1.]).view_as(width),
                 u=torch.zeros_like(width), regional=[torch.zeros(1, 6, 1, 1)]*3)
        f['local'] = f['fused'] = (width.repeat(1, 2, 1, 1)/12).log2()
        for mode, wh, xy in [('legacy', 17., .5), ('size', 8., .5), ('anchor', 8., .25),
                             ('fixed12', 12., .5), ('local', 17., .5)]:
            sel = choose(f, mode)
            torch.testing.assert_close(sel['wh'], torch.full_like(sel['wh'], wh))
            torch.testing.assert_close(sel['xy'], torch.full_like(sel['xy'], xy))
        f['obj'].fill_(1)
        for name in ('xy', 'wh'):
            torch.testing.assert_close(choose(f, 'anchor')[name], choose(f, 'legacy')[name])

    @torch.no_grad()
    def parity(self, device):
        block = Interaction('adaptive').to(device).eval()
        nn_data = [torch.randn(2, 256, w, w, device=device) for w in (24, 12, 6, 3)]
        block.out.weight.normal_(0., .1)
        field = ScaleField().to(device).eval()
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
            f = field(nn_data)
            f['extent'] = torch.tensor([[1., 1.], [.9, .8]], device=device)[:, None, None, :]
            base = block(list(nn_data), f, 96)
            replay = FrozenReadout(block).eval()
            for mode in MODES:
                replay.mode = mode
                out = replay(list(nn_data), f, 96)
                if mode == 'legacy':
                    torch.testing.assert_close(out, base, rtol=0, atol=0)
                    manual = interact(block, list(nn_data), f, replay.maps, 96)
                    torch.testing.assert_close(manual, base, rtol=0, atol=0)
                    rebuilt = torch.lerp(replay.maps['prior'], f['local'], (-f['u']).exp())
                    torch.testing.assert_close(rebuilt, f['fused'], rtol=0, atol=0)
                else:
                    self.assertGreater(float((out[0]-base[0]).abs().max()), 0.)
                torch.testing.assert_close(out[1:], base[1:], rtol=0, atol=0)
                self.assertTrue(torch.isfinite(out[0]).all())
            for mode, kind in [('fixed12', 'fixed'), ('local', 'local')]:
                replay.mode = mode
                actual = replay(list(nn_data), f, 96)
                block.kind = kind
                expected = block(list(nn_data), f, 96)
                block.kind = 'adaptive'
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_cpu(self):
        self.parity('cpu')

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'requires BF16 GPU')
    def test_bf16(self):
        self.parity('cuda')

    def test_provenance_and_guards(self):
        self.assertEqual(run.REFERENCE['config']['code'], version())
        record = dict(images=512, tiles=11136, metrics=copy.deepcopy(run.REFERENCE['metrics']['Adapt']))
        run.check_legacy(record)
        record['metrics']['S']['classes'][3] += .03
        with self.assertRaises(ValueError):
            run.check_legacy(record)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/'seed42-m8'
            p = src/'Adapt'/'epoch-05.pt'
            p.parent.mkdir(parents=True)
            p.touch()
            with self.assertRaises(ValueError):
                run.roots(src, src/'new')
            state = dict(step=22740, config=run.REFERENCE['config'], model=Pilot('Adapt').state_dict())
            torch.save(state, p)
            model = run.load_frozen(p, state['config'])
            self.assertFalse(model.training or any(t.requires_grad for t in model.parameters()))
            with self.assertRaises(ValueError):
                run.load_frozen(p, dict(state['config'], seed=41))

    def test_resume_and_fail_closed(self):
        item = dict(images=512, tiles=11136, metrics=run.REFERENCE['metrics']['Adapt'])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            key = dict(test=True)
            for mode in MODES:
                folder = out/mode
                folder.mkdir()
                pred = folder/'predictions_A.json'
                pred.write_text('[]', encoding='utf8')
                run.write_json(folder/'complete.json', dict(item, mode=mode, run=key,
                                                           prediction_sha=run.digest(pred)))
            with patch.object(run, 'load_frozen', side_effect=AssertionError):
                reps = run.infer_all(out/'missing', out, None, None, key, 0)
                self.assertEqual(tuple(reps), MODES)
                (out/'size'/'predictions_A.json').write_text('[{}]', encoding='utf8')
                with self.assertRaisesRegex(ValueError, 'bad cached predictions'):
                    run.infer_all(out/'missing', out, None, None, key, 0)
                path = out/'legacy'/'complete.json'
                invalid = run.read(path)
                invalid['metrics']['A']['AP'] -= 1.
                run.write_json(path, invalid)
                with self.assertRaisesRegex(ValueError, 'replay discrepancy'):
                    run.infer_all(out/'missing', out, None, None, key, 0)

    def test_budget_ties_and_floor(self):
        scores = np.array([.9, .8, .8, .7])
        fp = np.array([0, 1, 1, 1])
        tp = 1-fp
        curve = operating_points(scores, fp, tp, tp, 2, 1, 1, (1, 2, 4))
        self.assertEqual(curve['1']['fp_per_image'], 0)
        self.assertEqual(curve['2']['fp_per_image'], 2)
        self.assertIsNone(curve['4'])
        self.assertEqual(curve['2']['tiny_recall'], 100.)

    @torch.no_grad()
    def test_full_synthetic(self):
        model = Pilot('Adapt').eval().requires_grad_(False)
        model.interact.out.weight.normal_(0., .1)
        model.interact = FrozenReadout(model.interact).eval()
        gt = dict(images=[dict(id=k, width=800, height=800) for k in (1, 2)],
                  categories=[dict(id=k, name=str(k)) for k in range(1, 10)], info={},
                  annotations=[dict(id=k, image_id=k, bbox=[4, 6, 8, 8], area=64, iscrowd=0,
                                    category_id=1) for k in (1, 2)])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            reports = {}
            for mode in MODES:
                path = root/mode
                path.mkdir()
                item = run.evaluate(model, Mini(), 0, mode, path, gt, 'cpu')
                self.assertEqual(item['audit']['groups']['all']['views'], 4)
                self.assertEqual(sum(item['query_counts_by_tile'].values()), 2)
                item.update(seconds=0, peak_reserved_GiB=0, run={'test': True})
                reports[mode] = item
            with patch.object(run, 'DRAWS', 30):
                summary = run.statistics(root/'no_files', root, reports, gt)
                # A second pass must reuse all saved statistical draws.
                with patch.object(run, 'bootstrap', side_effect=AssertionError):
                    again = run.statistics(root/'no_files', root, reports, gt)
                    self.assertEqual(again['pairs'], summary['pairs'])
            self.assertEqual(len(summary['pairs']), 6)
            run.export(root, summary)
            with zipfile.ZipFile(root/'diagnostics-e5.zip') as archive:
                self.assertEqual(set(archive.namelist()), set(FILES))
                self.assertIsNone(archive.testzip())


if __name__ == '__main__':
    unittest.main()
