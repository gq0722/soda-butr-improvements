"""Opt-in one-off publication of two in-memory aggregates; never stage the worktree."""

import os
from pathlib import Path
import re
import subprocess
import tempfile
import json
from .inputs import BASE, ELIGIBLE
from .geometry import ROOT
from choice.publish import BASES
from soda_formal.data import require


def publish(stage, files, repo=ROOT):
    require(
        stage in ELIGIBLE and set(files) == {"PEER.md", "peer.json"},
        "unexpected publication",
    )
    require(
        all(isinstance(b, bytes) and 0 < len(b) <= 2 * 1024**2 for b in files.values()),
        "bad report sizes",
    )
    data = json.loads(files["peer.json"])
    require(
        data["stage"] == stage and data["training_source"] == BASE, "wrong experiment"
    )
    branch = "refs/heads/results/peer30-" + stage
    dest = "peer30_results/" + stage + "/"
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(
            os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"), GIT_TERMINAL_PROMPT="0"
        )

        def git(*argv, raw=None):
            return (
                subprocess.run(
                    ["git", *argv],
                    input=raw,
                    stdout=subprocess.PIPE,
                    cwd=repo,
                    env=env,
                    timeout=120,
                    check=True,
                )
                .stdout.decode("utf-8")
                .strip()
            )

        for extra in ([], ["--push"]):
            url = git("remote", "get-url", *extra, "--all", "origin")
            require(url.removesuffix(".git") in BASES, "check repository origin")
        parent = git("rev-parse", "HEAD")
        require(
            git("rev-parse", "HEAD^") == BASE
            and all(
                n.startswith("peer_audit/")
                for n in git("diff", "--name-only", BASE, parent).splitlines()
            ),
            "use the independent audit commit, direct child of training source",
        )
        git("read-tree", parent)
        require(
            not git(
                "diff",
                "--name-only",
                parent,
                "--",
                "peer_audit",
                "structure30",
                "choice",
                "soda_formal",
                "pilot",
                "replication",
                "aligned30",
                "diagnose",
                "labels.zip",
            )
            and not git(
                "ls-files", "--others", "--exclude-standard", "--", "peer_audit"
            ),
            "changed code",
        )
        for n in sorted(files):
            sha = git("hash-object", "-w", "--stdin", raw=files[n])
            git("update-index", "--add", "--cacheinfo", "100644", sha, dest + n)
        tree = git("write-tree")
        require(
            set(git("diff", "--name-only", parent, tree).splitlines())
            == {dest + n for n in files},
            "non-report change",
        )

        def remote():
            head = git("ls-remote", "--heads", "origin", branch)
            if not head:
                return ""
            ident, ref = head.split()
            require(
                ref == branch and re.fullmatch(r"[0-9a-f]{40}", ident), "bad reference"
            )
            return ident

        sha = remote()
        if sha:
            git("fetch", "--no-tags", "--no-write-fetch-head", "origin", branch)
            require(
                git("rev-parse", sha + "^{tree}") == tree
                and git("rev-list", "--parents", "-1", sha).split() == [sha, parent],
                "existing branch differs; do not overwrite",
            )
        else:
            sha = git(
                "commit-tree",
                tree,
                "-p",
                parent,
                "-m",
                "Report matched cross-tile recall for " + stage,
            )
            git("push", "--quiet", "origin", sha + ":" + branch)
        require(remote() == sha, "remote SHA mismatch")
        print("PEER_VERIFIED", branch, sha)
        return sha
