"""Offline decision tests plus CUDA data and training parity on synthetic views."""

import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch

from . import prefetch as io
from .protocol import write_json
from pilot.checks import fixture


class Demo:
    def __init__(self):
        self.sizes = {"1": (1600, 800)}
        self.x, self.flags, self.rows, self.meta = fixture(128)

    def __getitem__(self, i):
        row = self.rows[i % 2]
        if i % 5 == 0:
            row = {k: v[:0] for k, v in row.items()}
        return self.x[i % 2], self.flags[i % 2], row, ("1", i, 0)


class TestPrefetch(unittest.TestCase):
    def test_selection(self):
        rows = [
            dict(
                arm=a,
                prefetch=f,
                seconds=0.45 if f else 0.5,
                allocated=12,
                reserved=13,
                final_free=7,
                total=23.64,
            )
            for a in ("Size", "SemGate")
            for f in [False, True]
        ]
        self.assertTrue(io.decide(rows, 40000, 130)["enabled"])
        self.assertFalse(io.decide(rows, 1000, 130)["enabled"])
        rows[1]["reserved"] = 17
        self.assertFalse(io.decide(rows, 40000, 130)["enabled"])
        rows[1].update(reserved=12, seconds=0.501)
        self.assertFalse(io.decide(rows, 40000, 130)["enabled"])
        rows[1]["seconds"] = rows[3]["seconds"] = 0.495
        self.assertFalse(io.decide(rows, 40000, 130)["enabled"])

    def test_restore(self):
        with self.assertRaises(InterruptedError):
            with io.use_loader(True):
                self.assertIs(io.train.make_loader, io.ahead)
                raise InterruptedError
        self.assertIs(io.train.make_loader, io.BASE_LOADER)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for arm in io.ARMS:
                for e in range(1, 6):
                    d = root / arm / f"e{e}"
                    d.mkdir(parents=True)
                    if e == 5 and arm == "SemGate":
                        write_json(d / "progress.json", dict(step=4 * io.STEPS + 100))
                    else:
                        write_json(d / "done.json", {})
            result = io.calibrate(root, {"test": True})
            self.assertFalse(result["enabled"])
            self.assertEqual(result["remaining_updates"], io.STEPS - 100)
            self.assertEqual(io.calibrate(root, {"test": True}), result)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required"
    )
    def test_transfer_and_update(self):
        torch.set_num_threads(2)
        torch.manual_seed(8)
        data = Demo()
        io.verify(data, range(32))
        self.assertEqual(len(list(io.ahead(data, [], 0, 16))), 0)
        # Each call has the same model seed, pairs and effective batch.
        reports = []
        streams = []
        for loader in (io.BASE_LOADER, io.ahead):
            state = io.train.build("SemGate", None, "cuda")
            # Compare actual forward inputs bitwise at each microbatch,
            # avoiding the nondeterministic GPU reductions in backward.
            seen = []

            def record(module, args):
                x, flags, targets, links, extent = args
                h = hashlib.sha256(repr(links).encode())
                tensors = [x, flags, extent] + [v for t in targets for v in t.values()]
                for val in tensors:
                    h.update(repr((val.shape, val.dtype)).encode())
                    h.update(val.cpu().contiguous().numpy().tobytes())
                seen.append(h.hexdigest())

            hook = state[0].register_forward_pre_hook(record)
            log = []
            for step, batch in enumerate(loader(data, range(48), 0, 16)):
                log.append(io.train.update(state, batch, data.sizes, 8, step))
            self.assertEqual(len(log), 3)
            hook.remove()
            self.assertEqual(len(seen), 6)
            streams.append(seen)
            reports.append(log)
            del state, batch
            io.train.release()
        self.assertEqual(*streams)
        for key in ("detect", "local", "center", "region", "mean_queries"):
            self.assertEqual(reports[0][0][key], reports[1][0][key])
        for old, new in zip(*reports):
            self.assertEqual(old["links"], new["links"])
            self.assertTrue(all(math.isfinite(v) for v in [*old.values(), *new.values()]))
