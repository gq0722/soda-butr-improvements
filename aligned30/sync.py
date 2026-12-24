"""Opt-in, non-forcing sync of the batch scorecards to a dedicated result branch."""
import os
import subprocess

from soda_formal.guard import REPO

BRANCH='results/aligned30-batch-seed42'
TARGET='gq0722/soda-butr-improvements'
REMOTES={prefix+TARGET+suffix for prefix in (
    'https://github.com/','git@github.com:','ssh://git@github.com/') for suffix in ('','.git')}


def git(*args):
    return subprocess.run(['git',*args],cwd=REPO,timeout=60,check=True,capture_output=True,
                          text=True,env=dict(os.environ,GIT_TERMINAL_PROMPT='0',
                          GCM_INTERACTIVE='Never',GIT_SSH_COMMAND='ssh -o BatchMode=yes')).stdout.strip()


def validate():
    if git('branch','--show-current')!=BRANCH:
        raise ValueError('Use the separate result branch '+BRANCH+' for --push')
    if git('remote','get-url','--push','--all','origin') not in REMOTES:
        raise ValueError('Expected a single push remote for the SODA GitHub project')


def sync(paths,message):
    validate()
    safe=[]
    for path in sorted(set(paths)):
        if not path.exists():continue
        rel=path.resolve().relative_to(REPO.resolve())
        if (rel.parts[:2]!=('aligned30_results','seed42') or path.is_symlink()
            or path.suffix not in ('.md','.json','.html') or path.stat().st_size>1_000_000):
            raise ValueError('unexpected output file')
        safe.append(rel.as_posix())
    if safe:
        git('add','--',*safe)
        if git('diff','--cached','--name-only','--',*safe):
            git('commit','--only','-m',message,'--',*safe)
    git('push','origin',f'HEAD:refs/heads/{BRANCH}')
    return git('rev-parse','--short','HEAD')
