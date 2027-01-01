"""Offline tests use label geometry and synthetic hit sets only."""

import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

from . import inputs, publish
from .report import files_for, groups_for_bootstrap, report, save, delta_table
from .inputs import GROUPS, EXTRA, BASE, CONTRASTS, matched
from structure30.plan import protocol
from structure30.delivery import package
from soda_formal.data import digest


def dump(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data), encoding="utf8")


def fake_rows(stage, gt, bins, hitsets, root, seed, large=False):
    details = {}
    records = []
    for arm, hit in hitsets.items():
        n = len(set.union(*bins.values()))
        pt = (
            None if hit is None else dict(threshold=0.2, tiny_recall=100 * len(hit) / n)
        )
        info = dict(
            curves={"20": pt},
            recall20={
                k: dict(n=len(v), hit=None if hit is None else len(hit & v))
                for k, v in bins.items()
            },
        )
        if large:
            d = root / "val5017" / f"{seed}-{arm}"
            dump(d / "local.json", dict(hits=sorted(hit) if hit is not None else None))
            info.update(
                key=dict(seed=seed, arm=arm, epoch=5),
                local_sha256=digest(d / "local.json"),
            )
            dump(d / "done.json", info)
        else:
            d = root / f"seed{seed}-m8" / arm / "e5"
            preds = [
                dict(
                    image_id=a["image_id"],
                    category_id=a["category_id"],
                    bbox=a["bbox"],
                    score=0.9,
                )
                for a in gt["annotations"]
                if hit is not None and a["id"] in hit
            ]
            dump(d / "predictions_A.json", preds)
            sha = digest(d / "predictions_A.json")
            dump(
                d / "audit.json",
                dict(
                    key=dict(sha=sha, version=1, point=pt),
                    hits=sorted(hit) if hit is not None else None,
                ),
            )
            metric = dict(AP=0.0, APeS=0.0, AP50=0.0, AP75=0.0, classes=[0.0] * 9)
            records.append(
                dict(
                    epoch=5,
                    seed=seed,
                    arm=arm,
                    prediction_sha256=dict(A=sha, S=sha),
                    metrics=dict(A=metric, S=metric),
                    snapshot_sha256="0" * 64,
                )
            )
        details[arm] = info
    pairs = []
    for a, b in CONTRASTS:
        if a in hitsets and b in hitsets:
            value = dict(delta=0.0, ci95=[0.0, 0.0], valid=1000)
            pairs.append(
                dict(
                    left=a,
                    right=b,
                    matched20=matched(hitsets[a], hitsets[b], bins),
                    AP=value,
                    APeS=value,
                )
            )
    return dict(arms=details, pairs=pairs), records


def mock_stage(root):
    stage = "03-pair44"
    gt, index, groups, bins, _ = inputs.geometry(root, "fastdev")
    sel = {key: min(groups[key]) for key in GROUPS}
    hitsets = {
        "R": {sel["repair"]},
        "ABC": {sel["repair"], sel["context"]},
        "ABC_off": set(),
        "ABC_self": None,
    }
    detail, rows = fake_rows(stage, gt, bins, hitsets, root, 44)
    cfg = protocol(44)
    dump(root / "identity.json", dict(source_sha=BASE, config=cfg))
    summary = dict(
        stage=stage, source_sha=BASE, records=rows, config=cfg, epochs_completed=10
    )
    paired = dict(fastdev={"44": {"5": detail}}, means={}, validation=None)
    package(root, stage, summary, paired)
    return root / "deliveries" / stage


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "run"
        self.root.mkdir()

    def test_gt_identity_and_disjoint_groups(self):
        gt, idx, groups, bins, info = inputs.geometry(self.root, "fastdev")
        self.assertEqual(len(gt["images"]), 512)
        self.assertEqual(len(idx), 510)
        self.assertEqual([len(groups[g]) for g in GROUPS], [22, 192, 73, 223])
        self.assertEqual(groups["no_peer"], bins["other"])
        self.assertLessEqual(groups["context64"], groups["context"])
        self.assertLessEqual(groups["context"], groups["context16"])
        self.assertEqual([len(groups[g]) for g in EXTRA], [218, 166])
        self.assertEqual(info["total"]["overlap_cut_context"], 2)
        self.assertEqual(info["total"]["gain_distinguishable_32"], 11)
        self.assertEqual(info["total"]["context_coded"], 10)

    def test_cluster_bootstrap_fixed_threshold(self):
        # Two correlated gains come from one image, the loss from another.
        idx = {1: (0,), 2: (0,), 3: (1,)}
        groups = {k: {1, 2, 3} for k in GROUPS + EXTRA}
        counts = np.array([[1, 1, 0], [0, 2, 0], [2, 0, 0], [0, 0, 2]])
        prepared = groups_for_bootstrap(idx, groups, counts)
        t = delta_table(prepared, {1, 2}, {3})["context"]
        self.assertEqual(t["valid"], 3)
        self.assertAlmostEqual(t["delta_recall_pp"], 100 / 3)
        np.testing.assert_allclose(
            t["conditional_ci95"], np.percentile([100 / 3, -100, 100], [2.5, 97.5])
        )
        self.assertIsNone(delta_table(prepared, None, {1}))
        self.assertEqual(
            delta_table(prepared, {1}, {1})["context"]["conditional_ci95"], [0, 0]
        )

    def test_report_replays_original_images_and_rejects_changes(self):
        with redirect_stdout(io.StringIO()):
            target = mock_stage(self.root)
            data = report(self.root)
            rec = data["results"]["fastdev"]["seeds"]["44"]["pairs"]
            self.assertEqual(len(rec), 3)
            self.assertEqual(rec[0]["groups"]["context"]["net"], 1)
            classes = rec[0]["groups"]["context"]["by_class"]
            self.assertEqual(len(classes), 9)
            self.assertEqual(sum(v["n"] for v in classes.values()), 192)
            self.assertEqual(sum(v["net"] for v in classes.values()), 1)
            self.assertEqual(rec[0]["groups"]["repair"]["net"], 0)
            self.assertIsNone(rec[-1]["groups"])
            blobs = files_for(data)
            self.assertEqual(set(blobs), {"PEER.md", "peer.json"})
            self.assertNotIn(b'"hits":', blobs["peer.json"])
            self.assertNotIn(b'"image_id":', blobs["peer.json"])
            self.assertIn("缺少工作点", blobs["PEER.md"].decode())
            save(self.root, self.root.parent / "report", blobs)
            save(self.root, self.root.parent / "report", blobs)
            with self.assertRaises(ValueError):
                save(self.root, self.root / "inside", blobs)
            with self.assertRaises(ValueError):
                save(self.root, self.root.parent / "report", dict(blobs, extra=b"bad"))
            (self.root / "seed44-m8" / "R" / "e5" / "predictions_A.json").write_text(
                "[]", encoding="utf8"
            )
            with self.assertRaisesRegex(ValueError, "prediction hash"):
                report(self.root)
            (target / "export" / "REPORT.md").write_text("changed", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "sealed report"):
                inputs.stage_info(self.root)

    def test_large_group_hitset_provenance(self):
        bins = dict(visible={1, 2}, other={3, 9})
        hits = {"R": {1, 3}, "ABC": {2, 9}}
        d, _ = fake_rows("04b-valpair", None, bins, hits, self.root, 45, True)
        got = inputs.collect_hits(
            self.root, "04b-valpair", "val5017", 45, None, bins, None, d
        )
        self.assertEqual(got, hits)
        dump(self.root / "val5017" / "45-ABC" / "local.json", dict(hits=[1, 2, 3]))
        with self.assertRaisesRegex(ValueError, "cache mismatch"):
            inputs.collect_hits(
                self.root, "04b-valpair", "val5017", 45, None, bins, None, d
            )

    def test_mismatched_totals_and_bad_inputs(self):
        with self.assertRaises(ValueError):
            inputs.stage_info(self.root)
        dump(self.root / "identity.json", dict(source_sha=BASE, config=protocol(44)))
        with self.assertRaisesRegex(ValueError, "no complete e5"):
            inputs.stage_info(self.root)
        with self.assertRaisesRegex(ValueError, "unknown hit"):
            inputs.verify_hits({4}, {"tiny_recall": 0}, {"visible": {1}}, {})
        with self.assertRaisesRegex(ValueError, "lost operating point"):
            inputs.verify_hits(None, {"tiny_recall": 0}, {"visible": {1}}, {})

    def test_temporary_bare_remote_and_duplicate_push(self):
        repo = self.root / "repo"
        repo.mkdir()
        bare = self.root / "demo.git"

        def git(*args):
            return subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True
            ).stdout.strip()

        git("init", "-q")
        git("config", "user.name", "Test")
        git("config", "user.email", "test@example.invalid")
        git("config", "commit.gpgsign", "false")
        git("commit", "--allow-empty", "-qm", "base")
        base = git("rev-parse", "HEAD")
        (repo / "peer_audit").mkdir()
        (repo / "peer_audit" / "note.md").write_text("offline fixture", encoding="utf8")
        git("add", "peer_audit")
        git("commit", "-qm", "test")
        git("init", "--bare", "-q", str(bare))
        git("remote", "add", "origin", str(bare))
        stage = "03-pair44"
        blobs = {
            "PEER.md": b"table",
            "peer.json": json.dumps(dict(stage=stage, training_source=base)).encode(),
        }
        with (
            patch.object(publish, "BASE", base),
            patch.object(publish, "BASES", (str(bare).removesuffix(".git"),)),
            redirect_stdout(io.StringIO()),
        ):
            sha = publish.publish(stage, blobs, repo)
            self.assertEqual(sha, publish.publish(stage, blobs, repo))
            self.assertEqual(
                set(git("diff", "--name-only", "HEAD", sha).splitlines()),
                {f"peer30_results/{stage}/{n}" for n in blobs},
            )
            self.assertEqual(git("status", "--porcelain"), "")
            with self.assertRaises(ValueError):
                publish.publish(stage, dict(blobs, raw=b"no"), repo)
            with self.assertRaisesRegex(ValueError, "existing branch differs"):
                publish.publish(stage, {**blobs, "PEER.md": b"different"}, repo)
