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


def publish(root, repo=HERE.parent):
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"), GIT_TERMINAL_PROMPT="0")

        def git(*args, raw=None):
            return (
                subprocess.run(
                    ["git", *args], input=raw, cwd=repo, env=env, stdout=subprocess.PIPE, check=True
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
                "pilot",
                "diagnose",
                "src",
                "aligned30",
                "soda_formal",
            ),
            "uncommitted experiment code; review before publishing",
        )
        expected = []
        with zipfile.ZipFile(root / "choice30-seed42-m8.zip") as z:
            require(tuple(z.namelist()) == RESULT_FILES, "wrong archive")
            for name in RESULT_FILES:
                path = root / "export" / name
                require(not path.is_symlink() and path.stat().st_size < 5 * 1024**2, "invalid report")
                data = path.read_bytes()
                require(z.read(name) == data, "modified export")
                blob = git("hash-object", "-w", "--stdin", raw=data)
                git("update-index", "--add", "--cacheinfo", "100644", blob, DEST + name)
                expected.append(DEST + name)
        tree = git("write-tree")
        require(
            sorted(git("diff", "--name-only", parent, tree).splitlines()) == sorted(expected),
            "unexpected result tree",
        )

        def remote():
            row = git("ls-remote", "--heads", "origin", BRANCH)
            return row.split()[0] if row else ""

        sha = remote()
        if sha:
            git("fetch", "--no-tags", "--no-write-fetch-head", "origin", BRANCH)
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
                "Report scale-choice30 seed42 four-arm e5 and paired diagnostics",
            )
            git("push", "--quiet", "origin", sha + ":" + BRANCH)
        require(remote() == sha, "remote SHA mismatch")
        print("REMOTE_VERIFIED", BRANCH, sha)
        return sha
