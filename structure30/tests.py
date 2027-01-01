"""Offline protocol, network, statistics, restart and local-Git round trips."""

from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

# Load reference COCO first.
from . import stats, plan, run, delivery, train, validation
from aligned30.protocol import data
from aligned30.checkpoints import snapshot
from choice import publish
from choice.protocol import BASE
from pilot.checks import fixture
from pilot.model import Pilot
from pilot.engine import update
from soda_formal.train import LABELS, save, restore, write_json
from soda_formal.data import digest
from .field import positions, field_summary
from .model import StructuralBUTR, ScaleWrite, PeerRead, EdgeRead, align_views
from .data import StudyViews, order, coverage
from .plan import Clock, Limit, Pause, read


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        torch.manual_seed(44)
        torch.set_num_threads(2)


class Network(Base):
    def test_every_initial_output_matches_old_butr(self):
        images, _, _, _ = fixture(128)
        images = images.float() / 255
        meta = torch.tensor([[1, 0, 0], [1, 16, 0]])
        torch.manual_seed(44)
        with torch.no_grad():
            original = Pilot("BUTR").eval()(images, meta)[0]
            for arm in plan.ALL:
                net = StructuralBUTR(arm).eval()
                out = net(images, meta)[0]
                for k in ("pred_logits", "pred_boxes"):
                    torch.testing.assert_close(out[k], original[k], atol=0, rtol=0)
                self.assertIsNone(net.mods)
                self.assertIsNone(net.geometry)

    def test_zero_empty_mixed_and_nonzero_gradients(self):
        x, _, ts, marks = fixture(128)
        batch = torch.tensor([[1, 0, 0], [1, 16, 0]])
        empty = [{k: v[:0] for k, v in t.items()} for t in ts]
        state = train.make_state("ABC", 44, "cpu", None)
        net = state[0]
        for j, target in enumerate((empty, [ts[0], empty[1]], ts, ts)):
            net.observe = True
            rec = update(
                state,
                (x, batch, target, marks),
                {"1": (1600, 800)},
                2,
                499 + j,
                "cpu",
                2,
            )
            self.assertTrue(all(np.isfinite(x) for x in rec.values()))
            d = train.diagnostics(net)
        self.assertEqual(set(d["observed"]), {"A", "B_score", "B_box", "C"})
        self.assertEqual(len(d["observed"]["C"]), len(net.decoder.decoder.layers))
        for k in (
            "scale_write.field.weight",
            "scale_write.p2.weight",
            "scale_write.p3.weight",
            "edge_read.box.2.weight",
            "edge_read.score.2.weight",
            "peer_read.value.2.weight",
            "peer_read.reliability.2.weight",
        ):
            self.assertGreater(d["norms"][k], 0, k)
        net.intervention = "off"
        with self.assertRaises(ValueError):
            net(x.float(), batch, ts)
        net.eval()
        with torch.no_grad():
            for v in ("off", "self", None):
                net.intervention = v
                self.assertTrue(
                    torch.isfinite(net(x.float() / 255, batch)[0]["pred_logits"]).all()
                )

    def test_center_collision_and_aux_only(self):
        _, _, ts, _ = fixture(128)
        dup = [{k: v[[0, 0]] for k, v in t.items()} for t in ts]
        losses = ScaleWrite.loss(torch.zeros(2, 11, 32, 32), dup, torch.ones(2, 2), 128)
        self.assertEqual(float(losses["dense_size"] + losses["dense_category"]), 0.0)
        f = [torch.randn(2, 256, w, w) for w in (16, 8)]
        c = torch.randn(2, 64, 16, 16)
        m = ScaleWrite()
        torch.nn.init.normal_(m.p2.weight, std=0.04)
        reg, raw = m(c, f)
        no, raw2 = m(c, f, False)
        self.assertIs(no, f)
        torch.testing.assert_close(raw, raw2)
        for mode in ("flat", "uniform"):
            other, _ = m(c, f, True, mode)
            self.assertFalse(torch.allclose(reg[0], other[0]))

    def test_signed_edges_affect_box_path_only(self):
        edge = EdgeRead()
        torch.nn.init.normal_(edge.box[-1].weight, std=0.02)
        q = torch.randn(2, 4, 256)
        ref = torch.full((2, 4, 4), 0.3)
        maps = (torch.randn(2, 24, 8, 8), torch.randn(2, 24, 4, 4))
        args = (q, ref, maps, torch.ones(2, 2), 128)
        score, box = edge(*args)
        s2, b2 = edge(*args, "noside")
        torch.testing.assert_close(score, s2)
        self.assertFalse(torch.allclose(box, b2))

    def test_alignment_and_extent(self):
        ref = torch.tensor(
            [
                [[0.90, 0.25, 0.02, 0.02]],
                [[0.0875, 0.25, 0.02, 0.02]],
                [[0.90, 0.25, 0.02, 0.02]],
            ]
        )
        meta = torch.tensor([[1, 0, 0], [1, 650, 0], [2, 0, 0]])
        extent = torch.ones(3, 2)
        grid, ok = align_views(ref, meta, extent, 800)
        torch.testing.assert_close(grid[1, 0, 0], ref[1, 0, :2])
        self.assertTrue(ok[0, 1, 0] and ok[1, 0, 0])
        self.assertEqual(ok.sum().item(), 2)
        extent[0, 0] = 0.8
        self.assertFalse(align_views(ref, meta, extent, 800)[1].any())
        meta[1, 1] = 0
        self.assertFalse(align_views(ref, meta, torch.ones_like(extent), 800)[1].any())

    def test_no_cross_image_and_permutation(self):
        m = PeerRead()
        torch.nn.init.normal_(m.value[-1].weight, std=0.02)
        torch.nn.init.constant_(m.value[-1].bias, 1.0)
        ref = torch.full((3, 3, 4), 0.5)
        meta = torch.tensor([[1, 0, 0], [1, 16, 0], [7, 0, 0]])
        maps = tuple(torch.randn(3, 16, k, k, requires_grad=True) for k in (16, 8))
        q = torch.randn(3, 3, 256)
        extent = torch.ones(3, 2)
        out, valid, mass = m(q, ref, maps, meta, extent, 128)
        self.assertFalse(valid[-1].any())
        self.assertTrue(torch.all(out[-1] == 0) and torch.all(mass[-1] == 0))
        out[0].sum().backward()
        for field in maps:
            self.assertGreater(float(field.grad[1].abs().sum()), 0.0)
            self.assertEqual(float(field.grad[2].abs().sum()), 0.0)
        perm = torch.tensor([2, 0, 1])
        d, _, _ = m(
            q[perm],
            ref[perm],
            tuple(f[perm] for f in maps),
            meta[perm],
            extent[perm],
            128,
        )
        torch.testing.assert_close(d, out[perm])
        alt = m(q, ref, maps, meta, extent, 128, "self")[0]
        self.assertFalse(torch.allclose(out, alt))
        isolated = meta.clone()
        isolated[:, 0] = torch.arange(3)
        self.assertFalse(m(q, ref, maps, isolated, extent, 128)[0].any())

    def test_snapshot_can_replay_the_next_update(self):
        # Frozen inputs at a synthetic small scale. Restoring the optimizer and RNG
        # must recover the next parameters, not just the saved predictions.
        x, _, t, marks = fixture(128)
        batch = (x, torch.tensor([[1, 0, 0], [1, 16, 0]]), t, marks)
        state = train.make_state("ABC", 44, "cpu", None)
        args = (batch, {"1": (1600, 800)}, 2)
        update(state, *args, 499, "cpu", 2)
        last = self.root / "last.pt"
        cfg = dict(study="synthetic")
        save(last, state[0], state[2], cfg, 500, "cpu")
        snap = snapshot(last, 1)
        old = digest(snap)
        update(state, *args, 500, "cpu", 2)
        save(last, state[0], state[2], cfg, 501, "cpu")
        self.assertEqual(digest(snap), old)
        self.assertNotEqual(digest(last), old)
        state2 = train.make_state("ABC", 44, "cpu", None)
        with self.assertRaises(ValueError):
            restore(snap, state2[0], state2[2], {}, "cpu")
        step = restore(snap, state2[0], state2[2], cfg, "cpu")
        update(state2, *args, step, "cpu", 2)
        for a, b in zip(state[0].parameters(), state2[0].parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


class Evidence(Base):
    def test_frozen_layout_all_tiles_and_peer_support(self):
        sizes, tr, va = data()
        ds = StudyViews(None, LABELS, sizes, tr)
        val = StudyViews(None, LABELS, sizes, va)
        cfg = plan.protocol(44)
        self.assertEqual(ds.order_sha, cfg["train_layout"])
        self.assertEqual(val.order_sha, cfg["dev_layout"])
        self.assertEqual((len(ds), len(val)), (72760, 11136))
        for s in plan.SEEDS:
            ids = order(len(ds), s, 1)
            self.assertEqual(len(ids), 72768)
            self.assertEqual(ids[-8:], ids[:8])
            self.assertEqual(sorted(ids[:-8]), list(range(len(ds))))
            self.assertTrue((np.diff(np.array(ids).reshape(-1, 8), axis=1) == 1).all())
            self.assertNotEqual(ids, order(len(ds), s, 2))
        bins = stats.strata(stats.ground_truth(), val.rows)
        self.assertEqual((len(bins["visible"]), len(bins["other"])), (287, 223))
        cov = coverage(val)
        self.assertEqual(cov["empty"], 8828)
        truth = positions(val)
        self.assertEqual(sum(int((a <= 144).sum()) for _, a, _ in truth), 1067)
        audit = field_summary(
            [torch.tensor([[144.0, 0.0, 0.0, 1.0, 0.5, 0.2, 0.3, 0.5]])]
        )
        self.assertEqual(audit["tiny"]["mae_log2"], 0.0)
        self.assertEqual(cov["center_visible_boxes"], 287)
        self.assertTrue(set(validation.names_for()).isdisjoint(sizes))

    def test_split_after_matching_and_ties(self):
        gt = dict(
            images=[dict(id=1, width=800, height=800)],
            info={},
            categories=[dict(id=1, name="x")],
            annotations=[
                dict(
                    id=i,
                    image_id=1,
                    category_id=1,
                    area=100,
                    bbox=[i * 30, 20, 10, 10],
                    iscrowd=0,
                )
                for i in (1, 2)
            ],
        )
        detections = [
            dict(image_id=1, category_id=1, bbox=[30, 20, 10, 10], score=s)
            for s in (0.8, 0.8)
        ]
        hits = stats.tiny_hits(gt, detections, dict(threshold=0.8, tiny_recall=50.0))
        self.assertEqual(hits, {1})
        self.assertIsNone(stats.tiny_hits(gt, [], None))
        diff = stats.matched(hits, {2}, dict(visible={1}, other={2}))
        self.assertEqual(diff["visible"]["left_only"], 1)
        self.assertEqual(diff["other"]["right_only"], 1)

    def test_factorial_and_interaction(self):
        scores = {}
        draws = {}
        for a in plan.ALL:
            n = sum((i + 1) for i, k in enumerate("ABC") if k in a) + 4 * (
                "A" in a and "B" in a
            )
            scores[a] = dict(AP=n, APeS=2 * n)
            draws[a] = np.repeat(np.array([[n], [2 * n]]), 1000, axis=1)
        f = stats.factorial(draws, scores)
        self.assertEqual(
            [f[k]["AP"]["delta"] for k in ("A", "B", "C", "AB", "AC", "BC", "ABC")],
            [3, 4, 3, 4, 0, 0, 0],
        )
        self.assertEqual(stats.factorial({}, {}), {})
        row = dict(metrics=dict(AP=1.0, APeS=2.0))
        self.assertEqual(
            validation.delta(
                "L", "R", {"L": draws["A"], "R": draws["A"]}, {"L": row, "R": row}
            )["APeS"]["ci95"],
            [0.0, 0.0],
        )

    def test_validation_chunks_and_corrupt_resume(self):
        self.assertEqual(validation.ranges(range(17), 8), [(0, 8), (8, 16), (16, 17)])
        with self.assertRaises(ValueError):
            validation.ranges(range(3), 7)
        p = self.root / "v-0.npz"
        a = torch.tensor([[5, 10, 15, 20, 0.8, 0]], dtype=torch.float32)
        validation.write_chunk(p, 0, [a, a, torch.empty(0, 6)])
        validation.check_chunk(p, 0, 3)
        ds = SimpleNamespace(
            names=["1", "2"],
            sizes={"1": (1000, 800), "2": (800, 800)},
            rows=[("1", 0, 0), ("1", 200, 0), ("2", 0, 0)],
        )
        det = validation.merge(self.root, ds, Clock(self.root, 1))
        self.assertEqual(len(det), 1)
        self.assertEqual(det[0]["image_id"], 1)
        p.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            validation.check_chunk(p, 0, 3)

    def test_no_duplicate_jobs_and_no_selection(self):
        tasks = [job for s in plan.STAGES for job in plan.jobs(s)]
        self.assertEqual(len(tasks), 110)
        self.assertEqual(len(set(tasks)), 110)
        self.assertEqual(plan.jobs("02-trend")[0], (44, "R", 2))
        self.assertEqual(plan.jobs("11-long44")[0], (44, "R", 6))
        self.assertEqual(
            plan.caps("07-aux"),
            {(s, a): 5 for s in plan.SEEDS for a in ("R", "A", "B", "C", "ABC", "Aux")},
        )
        self.assertEqual(len(plan.val_arms("04b-valpair")), 2)
        self.assertEqual(len(plan.val_arms("08-val5017")), 8)
        self.assertEqual(len(plan.jobs("08-val5017")), 0)
        self.assertEqual(
            int(run.absolute_time("2027-01-05T18:00:00+08:00")),
            int(run.absolute_time("2027-01-05T10:00:00+00:00")),
        )
        with self.assertRaises(ValueError):
            run.absolute_time("2027-01-05T18:00:00")


class Orchestration(Base):
    def test_budget_stop_resume_and_extend(self):
        with patch.object(plan.time, "time", return_value=1000.0):
            initial = run.budget(self.root, 72, None)
            self.assertEqual(initial.remaining(), 72 * 3600)
            with self.assertRaises(ValueError):
                run.budget(self.root, 97, None)
            (self.root / "STOP").touch()
            with self.assertRaises(Pause):
                initial.guard()
            (self.root / "STOP").unlink()
            initial.guard()
        with patch.object(plan.time, "time", return_value=1000.0 + 72 * 3600):
            with self.assertRaises(Limit):
                run.budget(self.root, 72, None).guard()
            other = run.budget(self.root, 94, None)
            self.assertEqual(other.start, initial.start)
            self.assertEqual(other.remaining(), 22 * 3600)
            with self.assertRaises(Limit):
                run.budget(self.root, 94, initial.end + 10).guard(10)

    def test_chain_has_exact_job_and_replay_order(self):
        sequence = []
        replays = []
        completed = []

        def epoch(out, seed, arm, e, *args):
            sequence.append((seed, arm, e))

        def ablate(out, seed, arm, mode, *args):
            replays.append((seed, arm, mode))

        def report(out, stage, *args):
            completed.append(stage)

        for arm in ("R", "ABC"):
            write_json(
                self.root / f"probe-{arm}.json",
                dict(planning_minutes=[40.0, 54.0], seconds_per_tile=0.01),
            )
        with (
            patch.object(run, "setup", return_value=(None, None)),
            patch.object(run, "probes"),
            patch.object(run, "state"),
            patch.object(run, "release"),
            patch.object(run, "epoch_run", side_effect=epoch),
            patch.object(run, "ablation", side_effect=ablate),
            patch.object(run, "deliver", side_effect=report),
            patch.object(run, "send", return_value=False) as push,
            patch.object(
                run.shutil, "disk_usage", return_value=SimpleNamespace(free=100 * 2**30)
            ),
        ):
            run.chain(self.root, Clock(self.root, 1), "12-long45", True, "example")
        self.assertEqual(completed, list(plan.STAGES))
        self.assertEqual(push.call_count, len(plan.STAGES))
        self.assertEqual(
            sequence, [job for stage in plan.STAGES for job in plan.jobs(stage)]
        )
        self.assertEqual(
            sorted(replays),
            sorted(
                (s, a, m)
                for s in plan.SEEDS
                for a, modes in plan.REPLAY.items()
                for m in modes
            ),
        )

    def test_interrupted_epoch_and_snapshot_only_resume(self):
        # Exercise the real resume path, without a CUDA dependency.
        events = []

        def step(_, batch, sizes, micro, k):
            events.append(k)
            return dict(grad_norm=1.0, detect=0.25, links=0, mean_queries=250)

        def loader(ds, seq, *args):
            return range(len(seq) // 16)

        def save_stub(last, m, opt, cfg, k, device):
            write_json(last, dict(step=k))

        def restore_stub(path, *args):
            return read(path)["step"]

        class StopAfter25:
            def guard(self, x=0):
                if len(events) == 25:
                    raise Pause()

            def remaining(self):
                return 100000

        bare = SimpleNamespace(
            observe=False, observations=[], named_parameters=lambda: []
        )
        clk = Clock(self.root, 1)
        args = (self.root, 44, "R", 1, SimpleNamespace(sizes={}), None)
        with (
            patch.object(train, "STEPS", 50),
            patch.object(train, "make_state", return_value=(bare, None, None)),
            patch.object(train, "order", return_value=list(range(800))),
            patch.object(train, "make_loader", side_effect=loader),
            patch.object(train, "update", side_effect=step),
            patch.object(train, "save", side_effect=save_stub),
            patch.object(train, "restore", side_effect=restore_stub),
            patch.object(train, "evaluate_and_store") as ev,
            patch.object(train.torch.cuda, "reset_peak_memory_stats"),
            patch.object(
                train.shutil,
                "disk_usage",
                return_value=SimpleNamespace(free=100 * 2**30),
            ),
        ):
            args = (
                *args[:4],
                type("DS", (), {"sizes": {}, "__len__": lambda _: 800})(),
                None,
            )
            with self.assertRaises(Pause):
                train.epoch_run(*args, StopAfter25())
            self.assertEqual(events, list(range(25)))
            train.epoch_run(*args, clk)
            self.assertEqual(events, list(range(50)))
            self.assertEqual(ev.call_count, 1)
            train.epoch_run(*args, clk)
            self.assertEqual(len(events), 50)
            self.assertEqual(ev.call_count, 2)
            self.assertEqual(
                read(train.root_for(self.root, 44) / "R" / "epoch-01.pt")["step"], 50
            )

    def test_publish_local_bare_repo_whitelist_repeat_and_conflict(self):
        repo = self.root / "repo"
        repo.mkdir()
        remote = self.root / "demo.git"

        def git(*args):
            return subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True
            ).stdout.strip()

        git("init", "-q")
        git("config", "user.name", "Test")
        git("config", "user.email", "test@example.invalid")
        git("config", "commit.gpgsign", "false")
        git("commit", "--allow-empty", "-qm", "base")
        git("init", "--bare", str(remote))
        git("remote", "add", "origin", str(remote))
        head = git("rev-parse", "HEAD")
        stage = "03-pair44"
        m = BASE["metrics"]["BUTR"]
        record = dict(
            seed=44,
            arm="R",
            epoch=5,
            metrics=m,
            snapshot_sha256="0" * 64,
            prediction_sha256=dict(A="1" * 64, S="2" * 64),
        )
        summary = dict(source_sha=head, stage=stage, records=[record])
        paired = dict(fastdev={}, means={}, validation=None)
        pub = publish.publish
        with (
            redirect_stdout(StringIO()),
            patch.object(publish, "BASES", (str(remote).removesuffix(".git"),)),
            patch.object(delivery, "code_head", return_value=head),
            patch.object(
                delivery,
                "publish",
                side_effect=lambda root, experiment: pub(
                    root, repo, experiment=experiment
                ),
            ),
        ):
            with self.assertRaises(ValueError):
                pub(self.root, repo, experiment="struct30-invalid")
            delivery.package(self.root, stage, summary, paired)
            root = delivery.folder(self.root, stage)
            (root / "export" / "fake.pt").write_bytes(b"not-allowed")
            self.assertTrue(delivery.send(self.root, stage))
            sha = read(root / "sync.json")["sha"]
            self.assertTrue(delivery.send(self.root, stage, refresh=True))
            self.assertEqual(
                set(git("diff", "--name-only", "HEAD", sha).splitlines()),
                {"structure30_results/" + stage + "/" + p for p in plan.FILES},
            )
            self.assertEqual(git("status", "--porcelain"), "")
            different = self.root / "different"
            delivery.package(different, stage, dict(summary, foo="different"), paired)
            self.assertFalse(delivery.send(different, stage))
            self.assertEqual(
                git(
                    "ls-remote",
                    "--heads",
                    "origin",
                    "refs/heads/" + plan.PREFIX + stage,
                ).split()[0],
                sha,
            )
            (root / "export" / "metrics.csv").write_text("changed")
            with self.assertRaises(ValueError):
                delivery.send(self.root, stage)


if __name__ == "__main__":
    unittest.main()
