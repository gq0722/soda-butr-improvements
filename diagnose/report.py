"""Only compact, explicitly named aggregate artifacts can leave the diagnostic folder."""
import csv
import os
import zipfile

from cross_tile_geometry import DEFAULT_CLASSES
from soda_formal.train import write_json
from .stats import BUDGETS

FILES = ('REPORT.md', 'summary.json', 'classes.csv')


def export(out, summary):
    folder = out/'export'
    folder.mkdir(exist_ok=True)
    write_json(folder/'summary.json', summary)
    reports = summary['reports']
    lines = ['# Adapt e5 冻结权重诊断', '',
             '同一份 Adapt e5 权重，固定 fastdev 512 张原图。A 为原图 NMS，S 为跨切片软融合。',
             '各模式只改变推理时的取样方式。仅用于判断是否值得改动训练结构。', '',
             '| 模式 | A AP | A APeS | A AP50 | A AP75 | S AP | S APeS | 耗时（秒） | 显存峰值 GiB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    with (folder/'classes.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['mode', 'rule', 'AP', 'APeS', 'AP50', 'AP75', *DEFAULT_CLASSES])
        for name, item in reports.items():
            m = item['metrics']
            for k, v in m.items():
                writer.writerow([name, k, v['AP'], v['APeS'], v['AP50'], v['AP75'], *v['classes']])
            vals = [m['A'][k] for k in ('AP', 'APeS', 'AP50', 'AP75')]
            vals += [m['S']['AP'], m['S']['APeS'], item['seconds'], item['peak_reserved_GiB']]
            lines.append('| '+name+' | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
    lines += ['', '## 原图配对差值', '',
              '前两项分别检验同格尺寸与采样中心。下列均为 A，左减右。区间未做多重比较校正。', '',
              '| 对比 | AP 差与 95% 区间 | APeS 差与 95% 区间 | 有效次数 AP / APeS |',
              '|---|---:|---:|---:|']
    for p in summary['pairs']:
        def cell(d):
            l, h = d['ci95']
            return f"{d['delta']:+.3f} [{l:+.3f}, {h:+.3f}]"
        lines.append(f"| {p['left']} − {p['right']} | {cell(p['AP'])} | {cell(p['APeS'])} | "
                     f"{p['AP']['valid']} / {p['APeS']['valid']} |")
    lines += ['', '## 容许相同误检数时的极小目标召回', '',
              'IoU 0.5，使用整组同分预测。每格为召回率与实际每图误检。缺失表示保存的分数范围未覆盖该预算。', '',
              '| 模式 | 每图 ≤10 | 每图 ≤20 | 每图 ≤25 |', '|---|---:|---:|---:|']
    for name, curve in summary['curves'].items():
        def point(d):
            return '缺失' if d is None else f"{d['tiny_recall']:.2f}% / {d['fp_per_image']:.2f}"
        lines.append('| '+name+' | '+' | '.join(point(curve[str(b)]) for b in BUDGETS)+' |')
    if summary['missing_optional_curves']:
        lines.append('\n缺少旧预测文件，未比较 '+', '.join(summary['missing_optional_curves']))
    lines += ['', '## 特征取样', '',
              '按切片实例统计，重叠区域可能重复。误差为两轴对数宽高平均绝对误差。权重取 P3 对应的输入系数均值。', '',
              '| 模式 | 极小目标读出误差 | 极小目标中心落框外 | 截断极小目标落框外 | 标注中心区域系数 | 所有有效 P3 区域系数 |',
              '|---|---:|---:|---:|---:|---:|']
    def pct(v):
        return '缺失' if v is None else f'{100*v:.5f}%'
    for name, item in reports.items():
        a = item['audit']
        g = a['groups']
        t = g['tiny']
        error = f"{t['read_mae_log2']:.4f}" if t['views'] else '缺失'
        lines.append(f"| {name} | {error} | {pct(t.get('sample_outside'))} | "
                     f"{pct(g['tiny_cut'].get('sample_outside'))} | "
                     f"{pct(g['all']['native_weight_at_label'])} | {pct(a['regional_weight'])} |")
    lines += ['', '## 原版尺度来源核对', '',
              '最优混合下界使用真值计算，仅诊断，未输入模型。局部与区域误差在标注可见中心统计。', '',
              '| 切片组 | 数量 | 中心选中率 | 局部误差 | 区域误差 | 原融合误差 | 最优混合下界 | 区域胜率 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, v in reports['legacy']['audit']['groups'].items():
        if v['views']:
            vals = [v[k] for k in ('local_mae_log2', 'prior_mae_log2', 'native_fused_mae_log2',
                                   'oracle_lower_mae_log2')]
            lines.append(f"| {key} | {v['views']} | {pct(v['peak_cell_hit'])} | "+
                         ' | '.join(f'{x:.4f}' for x in vals)+f" | {pct(v['prior_win_rate'])} |")
    lines += ['', '分类别结果见 [classes.csv](classes.csv)，完整诊断见 [summary.json](summary.json)。',
              '', '原始结果提交 `'+summary['reference']+'`。']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    tmp = out/'diagnostics.partial'
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(folder/name, name)
    os.replace(tmp, out/'diagnostics-e5.zip')
