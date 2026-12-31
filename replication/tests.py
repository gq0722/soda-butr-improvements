"""Synthetic-only checks, including a real, local bare-Git handoff."""

import io
from argparse import Namespace
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import run, prior, delivery, replay
from .model import CenterGate, FrozenGate
from choice import train, publish
from choice.protocol import BASE, write_json, read
from choice.model import ScaleChoice
from choice.prior import contrast
from pilot.scale import Interaction
from pilot.checks import fixture
from pilot.model import Pilot
from diagnose.test_replay import Mini


def samples(arms):
    rng = np.random.default_rng(41)
    out = {k: rng.random((2, 1000)) for k in arms}
    for a in out.values():
        a[1, -34:] = np.nan
    return out


class Check(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        ctx = redirect_stdout(io.StringIO())
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    @torch.no_grad()
    def test_center_alpha(self):
        x = torch.tensor([[[[0.1, 0.2], [0.8, 0.9]]]])
        block = FrozenGate(Interaction("adaptive"), 0.434).eval()
        extent = torch.tensor([[[[1.0, 0.5]]]])
        for mode, expected in [
            ("native", x),
            ("half", x * 0 + 0.5),
            ("tile", x * 0 + 0.15),
            ("global", x * 0 + 0.434),
        ]:
            block.rule = mode
            torch.testing.assert_close(block.adjust_alpha(x, dict(extent=extent)), expected)
        c = CenterGate(Interaction("adaptive"))
        local = ScaleChoice(Interaction("adaptive"), "local_gate")
        self.assertEqual(
            sum(p.numel() for p in local.parameters()), sum(p.numel() for p in c.parameters())
        )
        a = torch.randn(1, 256, 2, 2)
        i = torch.tensor([[[[2]]]])
        for ok in (True, False):
            z = c.context_map(a, a[:, :, :1, :1], None, i, torch.full_like(i, ok, dtype=torch.bool))
            p = c.context(a)
            torch.testing.assert_close(z, p[:, :, 1:2, :1] if ok else p.mean((2, 3), keepdim=True))

    def test_actual_update(self):
        data = fixture(128)
        for arm in ("BUTR", "Half", "LocalGate", "CenterGate"):
            state = train.build(
                arm, None, "cpu", seed=41, interaction=CenterGate if arm == "CenterGate" else None
            )
            for i in range(3):
                report = train.update(state, data, {"1": (1600, 800)}, 2, i + 499, "cpu", 2)
                self.assertTrue(np.isfinite(report["detect"]))
            if arm == "CenterGate":
                self.assertGreater(train.telemetry(state[0].interact)["selector_grad_norm"], 0)
            del state

    def test_butr_epoch_report_without_gate(self):
        root = self.root / "seed41-m8"
        arm = root / "BUTR"
        arm.mkdir(parents=True)
        (arm / "epoch-01.pt").write_bytes(b"snapshot")

        def baseline(model, val, micro, workers, dest):
            for g in ("A", "S"):
                (dest / f"predictions_{g}.json").write_text("[]")
            return dict(images=512, tiles=11136, metrics=BASE["metrics"]["BUTR"])

        with (
            patch.object(train, "restore", return_value=train.STEPS),
            patch.object(train, "evaluate", side_effect=baseline),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch.object(torch.cuda, "max_memory_reserved", return_value=0),
        ):
            train.epoch_run(
                root, "BUTR", 1, {}, None, None, [], factory=lambda _: (torch.nn.Identity(), None, None)
            )
        result = train.verify_epoch(root, "BUTR", 1, {})
        self.assertNotIn("selection", result)
        self.assertEqual(result["metrics"], BASE["metrics"]["BUTR"])

    def test_frozen(self):
        ds = Mini()
        gt = dict(
            images=[dict(id=i, width=800, height=800) for i in (1, 2)],
            annotations=[
                dict(id=i, category_id=i, image_id=1, area=100, bbox=[5, 6, 10, 10], iscrowd=0)
                for i in range(1, 10)
            ],
            categories=[dict(id=i, name=str(i)) for i in range(1, 10)],
            info={},
        )
        net = Pilot("Adapt")
        net.interact = ScaleChoice(net.interact, "local_gate")
        cfg = dict(arm="LocalGate")
        file = self.root / "epoch-05.pt"
        torch.save(dict(step=22740, config=cfg, model=net.state_dict()), file)
        rec = dict(snapshot_sha256=prior.digest(file), config=cfg, selection=dict(alpha_mean=0.434))
        live = replay.load(file, rec)
        for rule in replay.MODES:
            info = replay.evaluate(live, ds, gt, self.root, rule, device="cpu", workers=0)
            if rule == "native":
                self.assertTrue(info["foreground"])
            self.assertEqual(set(info["metrics"]), {"A", "S"})
        self.assertEqual(
            len(replay.tiny_ap(gt, self.root / "predictions_A.json", info["metrics"]["A"]["APeS"])), 9
        )
        rec["snapshot_sha256"] = "bad"
        with self.assertRaises(ValueError):
            replay.load(file, rec)

    def test_prior_and_seed_unit(self):
        s = self.root / "source"
        s.mkdir()
        refs = BASE["metrics"]
        arms = ["LocalGate", "Half", "SemGate", "Size"]
        rows = {
            k: dict(config=dict(arm=k), metrics=refs["Adapt"], prediction_sha256=dict(A="src"))
            for k in arms
        }
        values = {k: r["A"] for k, r in refs.items()}
        values.update({k: refs["Adapt"]["A"] for k in arms})
        arrays = samples(values)
        for k, arr in arrays.items():
            cfg = rows[k]["config"] if k in rows else dict(BASE["config"], arm=k)
            key = dict(config=cfg, epoch=5, sha="src", metrics=values[k], count=1000, seed=20261223)
            write_json(
                s / f"draws_e5_{k}.json",
                dict(
                    key=key, draws=[[float(x) if np.isfinite(x) else None for x in line] for line in arr]
                ),
            )
        ref = dict(
            epochs={"5": rows},
            historical=refs,
            stats={"5": dict(pairs=[contrast(a, b, arrays, values) for a, b in combinations(values, 2)])},
        )
        result, _, _ = prior.recover(s, None, self.root, ref, None, None)
        self.assertEqual(len(result["pairs"]), 8)
        vals = {str(i): {k: dict(v) for k, v in values.items()} for i in (41, 42, 43)}
        vals["42"]["LocalGate"]["AP"] = 100
        self.assertAlmostEqual(
            prior.paired_summary(vals)[0]["AP"]["new_seeds_mean"],
            values["LocalGate"]["AP"] - values["BUTR"]["AP"],
        )
        path = s / "draws_e5_Half.json"
        a = read(path)
        a["draws"][0].reverse()
        write_json(path, a)
        with self.assertRaises(ValueError):
            prior.recover(s, None, self.root, ref, None, None)

    def test_stages(self):
        out = self.root / "work"
        out.mkdir()
        source = self.root / "old"
        source.mkdir()
        metrics = BASE["metrics"]["BUTR"]
        ref = dict(
            epochs={"5": dict(Half=dict(metrics=metrics))},
            historical=BASE["metrics"],
            stats={"5": dict(curves={})},
        )
        vals = {k: metrics["A"] for k in prior.ARMS}
        seen = []

        def stage(root, tag, info):
            seen.append((tag, list(info["runs"])))

        a = Namespace(out=out, source=source, pilot=None, command="all", push=True)
        with (
            patch.object(run, "archive", return_value=ref),
            patch.object(run, "ground_truth", return_value={"images": [0] * 512}),
            patch.object(run, "recover", return_value=({}, {}, vals)),
            patch.object(run, "details", return_value={}),
            patch.object(run, "replay", return_value={}),
            patch.object(run, "pending", return_value=0),
            patch.object(run, "MODES", ()),
            patch.object(run, "read", return_value={}),
            patch.object(run, "collect", return_value=({}, {}, vals)),
            patch.object(run, "output", side_effect=stage),
            patch.object(run, "send", side_effect=[False, True, True]),
            patch.object(run.shutil, "disk_usage", return_value=Namespace(free=40 * 2**30)),
        ):
            with self.assertRaises(SystemExit) as ex:
                run.run(a)
            self.assertEqual(ex.exception.code, 3)
            self.assertEqual(
                seen, [(delivery.FROZEN, []), (delivery.FIRST, ["41"]), (delivery.FINAL, ["41", "43"])]
            )
        with self.assertRaises(ValueError):
            run.validate_dirs(Namespace(source=source, out=source / "bad", pilot=None))

    def test_local_delivery(self):
        repo = self.root / "repo"
        repo.mkdir()
        remote = self.root / "demo.git"

        def git(*args):
            return subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True
            ).stdout.strip()

        git("init", "-q")
        git("config", "user.name", "Test")
        git("config", "user.email", "local@example.invalid")
        git("config", "commit.gpgsign", "false")
        git("commit", "--allow-empty", "-qm", "base")
        git("init", "--bare", str(remote))
        git("remote", "add", "origin", str(remote))
        m = BASE["metrics"]["BUTR"]
        info = dict(
            original=BASE["metrics"],
            runs={},
            replay=dict(
                modes={
                    "native": dict(
                        metrics=m,
                        foreground={"tiny": dict(views=2, mean=0.5, std=0.0, p10_p50_p90=[0.5] * 3)},
                    )
                },
                pairs=[],
            ),
            supplement=dict(pairs=[]),
            original_curves={},
        )
        original = publish.publish
        with (
            patch.object(publish, "BASES", (str(remote).removesuffix(".git"),)),
            patch.object(
                delivery,
                "publish",
                side_effect=lambda root, experiment: original(root, repo, experiment=experiment),
            ),
        ):
            for name in delivery.NAMES:
                delivery.output(self.root, name, info)
                self.assertTrue((self.root / "deliveries" / name / (name + ".zip")).is_file())
                self.assertTrue(delivery.send(self.root, name))
                self.assertTrue(delivery.send(self.root, name))
                sha = read(self.root / "deliveries" / name / "sync.json")["sha"]
                self.assertEqual(
                    set(git("diff", "--name-only", "HEAD", sha).splitlines()),
                    {f"replication_results/{name}/{f}" for f in delivery.FILES},
                )
            (self.root / "deliveries" / name / "export" / "summary.json").write_text("tamper")
            with self.assertRaises(ValueError):
                delivery.send(self.root, name)
