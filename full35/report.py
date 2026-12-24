"""Publish the allowlisted scorecard only. Checkpoints and detections stay on the host."""
import os
import subprocess

from aligned30.sync import REMOTES
from soda_formal.guard import REPO
from soda_formal.data import require
from soda_formal.train import write_json

BRANCH = 'results/butr-full35-seed42'
OUT = REPO/'full35_results'
KEYS = ('AP','APeS','AP50','AP75')


def git(*args):
    return subprocess.run(['git',*args],cwd=REPO,text=True,capture_output=True,timeout=45,check=True,
        env=dict(os.environ,GIT_TERMINAL_PROMPT='0',GCM_INTERACTIVE='Never',
                 GIT_SSH_COMMAND='ssh -o BatchMode=yes')).stdout.strip()


def validate():
    require(git('branch','--show-current')==BRANCH,'use '+BRANCH)
    require(git('remote','get-url','--push','--all','origin') in REMOTES,'unexpected origin')


def publish(s,push):
    if push:
        validate()
    OUT.mkdir(exist_ok=True)
    require(not OUT.is_symlink(),'results directory is a symlink')
    paths = [OUT/'summary.json',OUT/'README.md']
    require(not any(p.is_symlink() for p in paths),'unexpected report symlink')
    public = {k:s[k] for k in ('version','phase','gpu','torch','started','deadline','val_tiles','forecast',
            'calibration','plan','reserve','completed','runs','final_epoch','scores','selected','events') if k in s}
    write_json(paths[0],public)
    lines = ['# BUTR 全量对照','',f"当前阶段为 {s['phase']}。种子 42，训练 12,383 张，独立验证 5,017 张。",
             '','A 为固定原图 NMS，S 为同一批预测的跨切片软融合。使用转换标签，未使用官方忽略区域。','',
             '|模型与后处理|AP|极小 AP|AP50|AP75|','|---|---:|---:|---:|---:|']
    scores = s.get('scores',{})
    for name,r in sorted(scores.items()):
        lines.append('|'+name+'|'+'|'.join(f'{r[k]:.3f}' for k in KEYS)+'|')
    for l,r in [('FUSION-A','BUTR-A'),('FUSION-S','FUSION-A'),('BUTR-S','BUTR-A')]:
        if l in scores and r in scores:
            lines.append('|'+l+' − '+r+'|'+'|'.join(f'{scores[l][k]-scores[r][k]:+.3f}' for k in KEYS)+'|')
    lines+=['',f"两组共同完成 {s.get('completed',0)} 轮。主对照使用同一轮的 EMA 权重，差值单位为 AP 点。",'',
            '|模型|轮次|微批|本轮更新|秒/更新|训练峰值 MiB|','|---|---:|---:|---:|---:|---:|']
    for r in s.get('runs',[]):
        lines.append('|{arm}|{epoch}|{micro}|{updates}|{step_s:.3f}|{peak_MiB}|'.format(**r))
    tmp = paths[1].with_suffix('.tmp')
    tmp.write_text(chr(10).join(lines)+chr(10),encoding='utf8')
    os.replace(tmp,paths[1])
    if not push:
        return True
    rel = [p.relative_to(REPO).as_posix() for p in paths]
    try:
        git('add','--',*rel)
        if git('diff','--cached','--name-only','--',*rel):
            git('commit','--only','-m','BUTR full35 '+s['phase'],'--',*rel)
        git('push','origin','HEAD:refs/heads/'+BRANCH)
        print('SYNC',git('rev-parse','--short','HEAD'),flush=True)
        return True
    except (OSError,subprocess.SubprocessError):
        print('SYNC_PENDING local report saved, retry next milestone',flush=True)
        return False
