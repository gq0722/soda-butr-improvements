"""Offline tests. No server, weights, or non-local pushes."""

from argparse import Namespace
from contextlib import nullcontext, redirect_stdout
import io
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
import torch

from . import chain, prior, publish, report, train
from .protocol import (
    ARMS,
    BASE,
    DRAWS,
    PROBE_STEPS,
    RESULT_FILES,
    STEPS,
    config,
    digest,
    read,
    verify_epoch,
    write_json,
)
from .test_module import parity
from pilot.checks import fixture
from soda_formal.train import save, restore
from aligned30.checkpoints import snapshot
from aligned30.protocol import data


def fake_row(arm, e, cfg):
    sel = dict(alpha_mean=0.5, alpha_std=0.01)
    return dict(
        config=dict(cfg, arm=arm),
        step=e * STEPS,
        epoch=e,
        metrics=BASE["metrics"]["Adapt"],
        selection=sel,
        peak_reserved_GiB=1,
        images=512,
        tiles=11136,
    )


def fake_files(root, cfg):
    for arm in ARMS:
        write_json(
            root / f"probe_{arm}.json", dict(key=dict(cfg, arm=arm, steps=PROBE_STEPS), headroom_ok=True)
        )
        for e in range(1, 6):
            d = root / arm / f"e{e}"
            d.mkdir(parents=True)
            snap = d.parent / f"epoch-{e:02d}.pt"
            snap.write_bytes(f"{arm} {e}".encode())
            for g in ("A", "S"):
                write_json(d / f"predictions_{g}.json", [])
            row = fake_row(arm, e, cfg)
            row["snapshot_sha256"] = digest(snap)
            row["prediction_sha256"] = {g: digest(d / f"predictions_{g}.json") for g in ("A", "S")}
            write_json(d / "done.json", row)
    write_json(root / "paired_e5_size_fixed12.json", read(prior.HERE / "prior.json")["pairs"][0])


def fake_export(root):
    cfg = config()
    fake_files(root, cfg)

    def fake_draws(*args):
        a = np.zeros((2, DRAWS))
        a[1, -34:] = np.nan
        return a, dict.fromkeys(("10", "20", "25")), {}

    with (
        patch.object(report, "draws_for", side_effect=fake_draws),
        patch.object(report, "ground_truth", return_value={"images": [0] * 512}),
    ):
        summary = report.collect(root, cfg, None)
    report.export(root, summary)
    return summary


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        # Keep synthetic metrics and temporary Git refs out of production logs.
        capture = redirect_stdout(io.StringIO())
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_manifest(self):
        sizes, tr, va = data()
        ds = train.Views(train.IMAGES, train.LABELS, sizes, tr)
        order = train.schedule(ds.blocks(), 43)
        self.assertEqual((len(tr), len(va), len(order), len(set(order))), (3344, 512, 72768, 72760))
        self.assertEqual(config()["parent"], BASE["config"]["code"])

    def test_sampling(self):
        parity("cpu", False)

    def test_four_updates_and_resume(self):
        batch = fixture(128)
        sizes = {"1": [1600, 800]}
        initial = None
        for arm in ARMS:
            state = train.build(arm, None, "cpu")
            net, _, opt = state
            self.assertEqual(
                {id(p) for g in opt.param_groups for p in g["params"]}, {id(p) for p in net.parameters()}
            )
            net.interact.observe = True
            for i in range(4):
                info = train.update(state, batch, sizes, 2, i + 499, "cpu", 2)
                if i == 0:
                    if initial is None:
                        initial = info["detect"]
                    self.assertEqual(initial, info["detect"])
            if arm.endswith("Gate"):
                self.assertGreater(train.telemetry(net.interact)["selector_grad_norm"], 0.0)
                self.assertIsNotNone(net.interact.context.weight.grad)
            key = {"arm": arm}
            last = self.root / "last.pt"
            save(last, net, opt, key, 4, "cpu")
            snap = snapshot(last, ARMS.index(arm) + 1)
            expected = train.update(state, batch, sizes, 2, 503, "cpu", 2)
            save(last, net, opt, key, 5, "cpu")
            self.assertEqual(restore(snap, net, opt, key, "cpu"), 4)
            self.assertEqual(train.update(state, batch, sizes, 2, 503, "cpu", 2), expected)
            with self.assertRaises(ValueError):
                restore(last, net, opt, dict(arm="other"), "cpu")
            del state, net, opt

    def test_prior_adjacency(self):
        ref = read(prior.HERE / "prior.json")
        rng = np.random.default_rng(21)
        arrays = {}
        for name, row in ref["modes"].items():
            a = arrays[name] = rng.normal(size=(2, DRAWS))
            a[1, -34:] = np.nan
            d = self.root / name
            d.mkdir()
            draws = [[float(x) if np.isfinite(x) else None for x in y] for y in a]
            write_json(
                d / "statistics.json",
                dict(key=dict(run=ref["run"], mode=name, sha=row["sha"]), draws=draws),
            )
        for r in ref["pairs"]:
            for i, k in enumerate(("AP", "APeS")):
                r[k]["ci95"] = np.nanpercentile(
                    arrays[r["left"]][i] - arrays[r["right"]][i], [2.5, 97.5]
                ).tolist()
        write_json(self.root / "prior.json", ref)
        with patch.object(prior, "HERE", self.root):
            result = prior.compare(self.root)
            self.assertAlmostEqual(result["AP"]["delta"], 0.01458895556655)
            self.assertEqual(result["APeS"]["valid"], 966)
            p = self.root / "size" / "statistics.json"
            bad = read(p)
            bad["draws"][0].reverse()
            write_json(p, bad)
            with self.assertRaises(ValueError):
                prior.compare(self.root)

    def test_gate_stops_chain(self):
        a = Namespace(action="all", out=self.root / "out", diag=self.root / "old", pilot=None, push=True)
        a.diag.mkdir()
        a.out.mkdir()
        with self.assertRaises(ValueError):
            chain.paths(a.diag / "src", a.diag, None)
        with (
            patch.object(chain, "lock", lambda path: nullcontext()),
            patch.object(chain, "train_all") as train_fn,
            patch.object(chain, "publish") as pub,
        ):
            with self.assertRaises(ValueError):
                chain.action(a)
            train_fn.assert_not_called()
            pub.assert_not_called()

    def test_interrupted_epoch(self):
        # Use the real checkpoint and resume code with a lightweight optimizer.
        from contextlib import ExitStack
        from types import SimpleNamespace

        root = self.root / "test-run"
        arm = "Half"
        cfg = config()
        n = STEPS
        updates = []

        def stub_build(arm):
            model = torch.nn.Linear(2, 1)
            model.interact = SimpleNamespace(observe=False, last_stats=None)
            return model, None, torch.optim.SGD(model.parameters(), lr=0.1)

        def tick(state, batch, sizes, micro, step):
            updates.append(step)
            if step == 99:
                (self.root / "STOP").touch()
            return {"synthetic": True}

        def stub_validate(model, val, dest):
            for g in ("A", "S"):
                write_json(dest / f"predictions_{g}.json", [])
            return fake_row(arm, 1, cfg)

        def execute():
            train.epoch_run(root, arm, 1, cfg, SimpleNamespace(sizes={}), None, range(16 * n))

        with ExitStack() as stack:
            for name, val in dict(
                build=stub_build,
                update=tick,
                validate=stub_validate,
                save=lambda p, m, o, k, s, d: save(p, m, o, k, s, "cpu"),
                restore=lambda p, m, o, k, d: restore(p, m, o, k, "cpu"),
                make_loader=lambda ds, order, w, b: range(len(order) // b),
            ).items():
                stack.enter_context(patch.object(train, name, val))
            stack.enter_context(patch.object(torch.cuda, "reset_peak_memory_stats"))
            stack.enter_context(patch.object(torch.cuda, "max_memory_reserved", return_value=0))
            with self.assertRaises(train.Paused):
                execute()
            self.assertEqual(len(updates), 100)
            (self.root / "STOP").unlink()
            with patch.object(train, "validate", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    execute()
            self.assertTrue((root / arm / "epoch-01.pt").exists())
            self.assertFalse((root / arm / "e1" / "done.json").exists())
            execute()
            execute()
            self.assertEqual(updates, list(range(n)))

    def test_report_integrity(self):
        summary = fake_export(self.root)
        self.assertEqual(len(summary["stats"]["5"]["pairs"]), 6)
        self.assertEqual(summary["stats"]["5"]["pairs"][0]["left"], "SemGate")
        self.assertEqual(summary["stats"]["5"]["pairs"][0]["right"], "LocalGate")
        with zipfile.ZipFile(self.root / "choice30-seed42-m8.zip") as z:
            self.assertEqual(tuple(z.namelist()), RESULT_FILES)
        snap = self.root / "Size" / "epoch-03.pt"
        snap.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            verify_epoch(self.root, "Size", 3, summary["config"])

    def test_local_git_only(self):
        repo = self.root / "clone"
        remote = self.root / "local.git"
        out = self.root / "results"
        out.mkdir()
        fake_export(out)

        def git(*args):
            return subprocess.run(
                ["git", *args], cwd=repo, check=True, capture_output=True, text=True
            ).stdout.strip()

        repo.mkdir()
        git("init", "-q")
        git("config", "user.name", "Local tests")
        git("config", "user.email", "tests@example.invalid")
        git("config", "commit.gpgsign", "false")
        (repo / "choice").mkdir()
        (repo / "choice" / "example.py").write_bytes(b"# test\n")
        git("add", "choice/example.py")
        git("commit", "-q", "-m", "start")
        git("init", "--bare", str(remote))
        git("remote", "add", "origin", str(remote))
        (repo / "unrelated").write_bytes(b"keep")
        git("add", "unrelated")
        with (
            patch.object(publish, "BASES", (str(remote).removesuffix(".git"),)),
            redirect_stdout(io.StringIO()),
        ):
            first = publish.publish(out, repo)
            self.assertEqual(publish.publish(out, repo), first)
            self.assertEqual(git("diff", "--name-only", "--cached"), "unrelated")
            self.assertEqual(
                set(git("diff", "--name-only", "HEAD", first).splitlines()),
                {publish.DEST + n for n in RESULT_FILES},
            )
            (out / "export" / "REPORT.md").write_bytes(b"altered")
            with self.assertRaises(ValueError):
                publish.publish(out, repo)
