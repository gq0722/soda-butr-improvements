"""One table per exact evaluation horizon. Never merge seeds or 5017-image legacy scores."""
import argparse
from .protocol import (MODES,METRICS,OLD,ORIGINAL,STEPS,EPOCHS,check,read,result,code)

PAIRS=(
    ('YP2','Y11','检测层组合 P3–P5 改为 P2–P4，含颈部变化'),
    ('BUTR','G0','本地 BUTR 动态查询解码器替换'),
    ('Q300','G0','固定查询 600 → 300'),
    ('BG25','G0','纯背景对分类损失乘 0.25'),
    ('G1','G0','高层语义引导细节残差'),
    ('G2','G1','增加尺度辅助监督'),
    ('G3o','G2','用逐位置尺度概率调制特征'),
    ('G3o','G3v','尺度标签由可见框改为原图框'),
    ('G3o','G3m','逐位置尺度概率相对切片均值'),
    ('G3o','G0','尺度方案整体，包含多个改动'),
    ('H11','G3o','完整边界分支的额外贡献'),
    ('H11','H10','方向特征下学习边权的增量'),
    ('H11','H01','学习边权下方向特征的增量'),
    ('H11','K1','学习边权相对固定几何权重'),
    ('H11','G0','完整组合相对基础模型'),
)


def table(seed,epoch,version):
    rows={}
    for mode in MODES:
        p=result(seed,epoch,mode)
        if not p.exists() and seed==42 and epoch==1 and mode in ORIGINAL:p=OLD/(mode+'.json')
        if p.is_file():rows[mode]=check(read(p),mode,seed,epoch,version)
    return rows


def diff(rows,x,y):
    return {k:rows[x]['metrics'][k]-rows[y]['metrics'][k] for k in METRICS}


def render(seed,epoch,version):
    rows=table(seed,epoch,version)
    lines=[f'# 固定 30% 训练集 · 种子 {seed} · 第 {epoch} 轮',
           '',f'训练 3,344 张原图，累计 {STEPS*epoch:,} 次更新。开发集固定 512 张原图。均取当轮末次权重，采用 A 组原图评测。',
           '','## 实测结果','',
           '|模型|AP|AP50|AP75|极小目标 AP|','|---|---:|---:|---:|---:|']
    for mode,row in rows.items():
        lines.append('|'+mode+'|'+''.join(f"{row['metrics'][k]:.3f}|" for k in METRICS))
    missing=[m for m in ('Y11','YP2','BUTR','G0') if m not in rows]
    if missing:lines.extend(['','待补基线包括 '+'、'.join(missing)+'。'])
    lines.extend(['','## 同种子、同轮次的配对差值','',
        '单位为 AP 点。先用未舍入的数值相减，正值表示左侧模型的分数更高。仅显示已完成的配对。',
        '','|相减顺序|研究因素|ΔAP|ΔAP50|ΔAP75|Δ极小目标 AP|','|---|---|---:|---:|---:|---:|'])
    for x,y,note in PAIRS:
        if x in rows and y in rows:
            d=diff(rows,x,y)
            lines.append(f'|{x} − {y}|{note}|'+''.join(f'{d[k]:+.3f}|' for k in METRICS))
    if all(m in rows for m in ('H00','H10','H01','H11')):
        delta=[diff(rows,'H11','H10')[k]-diff(rows,'H01','H00')[k] for k in METRICS]
        lines.append('|H11 − H10 − H01 + H00|方向与边权的交互作用|'+''.join(f'{v:+.3f}|' for v in delta))
    lines.extend(['','## 九类 AP','',
        '|模型|行人|骑行者|自行车|摩托车|车辆|交通标志|信号灯|摄像头|警示锥|','|---|'+'---:|'*9])
    for mode,row in rows.items():
        lines.append('|'+mode+'|'+''.join(f'{x:.2f}|' for x in row['metrics']['classes']))
    lines+=['','跨家族仅比较相同数据和更新预算下的训练方案。不同预训练来源和损失函数不能用于单独归因结构。',
            '本表是转换标签上的筛选结果。不同训练种子的稳定性和未参与选型的确认集表现需单独报告。']
    path=result(seed,epoch,'G0').parent/'README.md'
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text('\n'.join(lines)+'\n',encoding='utf8')
    from .view import dashboard
    dashboard(path.with_name('comparison.html'),rows,seed,epoch,PAIRS)
    print('Updated',path,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--epoch',choices=EPOCHS,type=int,default=1)
    p.add_argument('--seed',choices=(41,42,43),type=int,default=42)
    a=p.parse_args()
    render(a.seed,a.epoch,code())
