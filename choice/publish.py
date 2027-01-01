"""Upload four aggregate files from a temporary Git index. Never use the user's index."""

import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

from .protocol import HERE, RESULT_FILES, require

BRANCH = "refs/heads/results/scale-choice30-seed42"
DEST = "choice30_results/seed42-m8/"
BASES = (
    "https://github.com/gq0722/soda-butr-improvements",
    "git@github.com:gq0722/soda-butr-improvements",
    "ssh://git@github.com/gq0722/soda-butr-improvements",
)


def publish(root, repo=HERE.parent, *, experiment=None):
    branch, dest, archive, files, title = (
        BRANCH,
        DEST,
        "choice30-seed42-m8.zip",
        RESULT_FILES,
        "Report scale-choice30 seed42 four-arm e5 and paired diagnostics",
    )
    if experiment is not None and experiment.startswith("struct30-"):
        from structure30.plan import FILES, STAGES

        stage = experiment.removeprefix("struct30-")
        require(stage in STAGES, "unexpected structure30 stage")
        branch = "refs/heads/results/" + experiment
        dest = "structure30_results/" + stage + "/"
        archive = experiment + ".zip"
        files = FILES
        title = "Report structure30 " + stage + " matched training and controls"
    elif experiment is not None:
        require(
            experiment
            in (
                "choice30-replication",
                "choice30-replication-seed41",
                "choice30-center",
                "choice30-frozen",
            ),
            "unexpected experiment",
        )
        branch = "refs/heads/results/" + experiment
        dest = "replication_results/" + experiment + "/"
        archive = experiment + ".zip"
        files = ("REPORT.md", "summary.json", "classes.csv", "seed42_pairs.json")
        title = "Report " + experiment + " and matched comparisons"
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"), GIT_TERMINAL_PROMPT="0")

        def git(*args, raw=None):
            return (
                subprocess.run(
                    ["git", *args],
                    input=raw,
                    cwd=repo,
                    env=env,
                    stdout=subprocess.PIPE,
                    check=True,
                    timeout=120,
                )
                .stdout.decode()
                .strip()
            )

        for args in ([], ["--push"]):
            url = git("remote", "get-url", *args, "--all", "origin")
            require(url.removesuffix(".git") in BASES, "unexpected remote; check origin")
        parent = git("rev-parse", "HEAD")
        git("read-tree", parent)
        require(
            not git(
                "diff",
                "--name-only",
                "HEAD",
                "--",
                "choice",
                "replication",
                "structure30",
                "pilot",
                "diagnose",
                "src",
                "aligned30",
                "soda_formal",
            ),
            "uncommitted experiment code; review before publishing",
        )
        expected = []
        with zipfile.ZipFile(root / archive) as z:
            require(tuple(z.namelist()) == files, "wrong archive")
            for name in files:
                path = root / "export" / name
                require(not path.is_symlink() and path.stat().st_size < 5 * 1024**2, "invalid report")
                data = path.read_bytes()
                require(z.read(name) == data, "modified export")
                blob = git("hash-object", "-w", "--stdin", raw=data)
                git("update-index", "--add", "--cacheinfo", "100644", blob, dest + name)
                expected.append(dest + name)
        tree = git("write-tree")
        require(
            sorted(git("diff", "--name-only", parent, tree).splitlines()) == sorted(expected),
            "unexpected result tree",
        )

        def remote():
            row = git("ls-remote", "--heads", "origin", branch)
            return row.split()[0] if row else ""

        sha = remote()
        if sha:
            git("fetch", "--no-tags", "--no-write-fetch-head", "origin", branch)
            require(
                git("rev-parse", sha + "^{tree}") == tree,
                "results branch already exists with different contents; no overwrite",
            )
        else:
            sha = git(
                "commit-tree",
                tree,
                "-p",
                parent,
                "-m",
                title,
            )
            git("push", "--quiet", "origin", sha + ":" + branch)
        require(remote() == sha, "remote SHA mismatch")
        print("REMOTE_VERIFIED", branch, sha)
        return sha
