"""Allowlisted aggregate results, with server-private files kept on the data disk."""
import os
import subprocess
from aligned30.sync import git,REMOTES
from soda_formal.data import require
from soda_formal.train import write_json
from . import protocol as p

BRANCH = 'results/aligned30-followup'


def validate():
    require(git('branch','--show-current')==BRANCH,'expected result branch '+BRANCH)
    require(git('remote','get-url','--push','--all','origin') in REMOTES,'unexpected push target')


def render(s):
    def cell(seed,m,e):
        rec = s['models'].get(f'{seed}-{m}-e{e}')
        if not rec:
            return '—'
        return '{AP:.3f} / {APeS:.3f}'.format(**rec['metrics'])
    def interval(x):
        lo,hi = x['interval95']
        return f"{x['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    n = sum(k.startswith('P0-') for k in s['comparisons'])
    lines = ['# 固定 30% 训练集的后续对照','',
             f"阶段 {s['phase']}。已补配对 {n}/13，新增训练和评测 {len(s['models'])}/40 个模型轮次。",
             '统一开发集 512 张原图，表内依次为 AP 与极小目标 AP。使用转换标签，未使用官方忽略区域。','',
             '|阶段|种子|模型|第 1 轮|第 2 轮|第 3 轮|第 4 轮|第 5 轮|',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    for stage,seed,m in p.stages(s.get('selection')):
        lines.append(f'|{stage}|{seed}|{m}|'+ '|'.join(cell(seed,m,e) for e in range(1,6))+'|')
    if s.get('selection'):
        choice = s['selection']
        lines += ['',f"种子 42 选出的复验对为 {choice['candidate']} 与 {choice['parent']}。"]
        if not choice['nonregressing']:
            lines += ['没有组合同时满足双指标不降且至少一个提高。当前选择仅用于探索性复验。']
    lines += ['','## 第 5 轮原图配对区间','',
              '每格为差值和 95% 区间。P0 的后五项为探索性比较。P1 交互项为 G1Q300 − G1 − Q300 + G0。','',
              '|阶段|种子|比较|总体 AP|极小目标 AP|有效次数|','|---|---:|---|---:|---:|---:|']
    for r in s['comparisons'].values():
        lines.append(f"|{r['stage']}|{r['seed']}|{r['label']}|{interval(r['AP'])}|{interval(r['APeS'])}|"
                     f"{r['AP']['valid']} / {r['APeS']['valid']}|")
    confirm = [r for r in s['comparisons'].values() if r['stage']=='P5']
    if len(confirm)==2:
        lines += ['','## 新种子复验','']
        for k in p.FIELDS:
            x,y = [r[k]['delta'] for r in confirm]
            lines.append(f"- {k} 两次差值为 {x:+.3f}、{y:+.3f}，平均差值 {(x+y)/2:+.3f}。")
    lines += ['','种子 42 用于选择。种子 41 和 43 仅复验训练随机性，仍使用同一开发集。区间反映原图抽样波动，未校正多重比较。']
    if s.get('issues'):
        lines += ['','需排查的项目包括 '+'、'.join(s['issues'])+'。']
    return '\n'.join(lines)+'\n'


def publish(s,push):
    if push:
        validate()
    p.OUT.mkdir(exist_ok=True)
    files = [p.OUT/'summary.json',p.OUT/'README.md']
    require(not p.OUT.is_symlink() and not any(f.is_symlink() for f in files),'unsafe output link')
    write_json(files[0],s)
    tmp = files[1].with_suffix('.tmp')
    tmp.write_text(render(s),encoding='utf8')
    os.replace(tmp,files[1])
    if not push:
        return True
    rel = [f.relative_to(p.REPO).as_posix() for f in files]
    try:
        git('add','--',*rel)
        if git('diff','--cached','--name-only','--',*rel):
            git('commit','--only','-m','Report aligned30 follow-up '+s['phase'],'--',*rel)
        git('push','origin','HEAD:refs/heads/'+BRANCH)
        print('SYNC',git('rev-parse','--short','HEAD'),flush=True)
        return True
    except (OSError,subprocess.SubprocessError):
        print('SYNC_PENDING retry at next milestone or with --sync-only',flush=True)
        return False
