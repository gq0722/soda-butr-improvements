"""Create a compact Markdown table and report archive, without images or checkpoints."""
import argparse
from pathlib import Path
import zipfile
import os

from aligned30.protocol import read, STEPS
from soda_formal.data import require
from .model import ARMS
from .run import OUT


def export(root: Path):
    rows, files, setup = [], [], None
    for e in range(1, 6):
        for arm in ARMS:
            path = root/arm/f'e{e}'/'done.json'
            if not path.is_file():
                continue
            record = read(path)
            cfg = record['config'].copy()
            require(cfg.pop('arm') == arm and record['step'] == e*STEPS, 'incomplete run')
            setup = setup or cfg
            require(cfg == setup, 'do not combine different protocols')
            files.append(path)
            for g, m in record['metrics'].items():
                values = [f"{m[k]:.3f}" for k in ('AP', 'APeS', 'AP50', 'AP75')]
                rows.append('| '+' | '.join([str(e), arm, g, *values])+' |')
    require(rows, 'no completed evaluations')
    files.extend(p for p in sorted(root.glob('paired_e*.json')) if read(p)['config'] == setup)
    for arm in ARMS:
        probe = root/f'probe_{arm}.json'
        if probe.is_file():
            key = read(probe)['key']
            if all(key.get(k) == v for k, v in setup.items()):
                files.append(probe)
    md = ['# BUTR pilot · fastdev512 · converted labels', '',
          f"Seed {setup['seed']} · micro {setup['micro']} · code {setup['code']}", '',
          '| Epoch | Model | Rule | AP | APeS | AP50 | AP75 |',
          '|---:|---|---|---:|---:|---:|---:|', *rows]
    for path in files:
        if path.name.startswith('paired_'):
            r = read(path)
            md.append('')
            md.append(f"e{r['epoch']} {r['contrast']} (paired image bootstrap, 95% CI)")
            for key in ('AP', 'APeS'):
                d = r[key]
                lo, hi = d['interval95']
                md.append(f"- {key} {d['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]  n={d['valid']}/{r['draws']}")
    text = '\n'.join(md)+'\n'
    (root/'REPORT.md').write_text(text, encoding='utf8')
    out = root/f'pilot-{root.name}.zip'
    tmp = out.with_suffix('.partial')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('REPORT.md', text)
        for path in files:
            require(path.resolve().is_relative_to(root.resolve()), 'path outside results')
            archive.write(path, path.relative_to(root))
    os.replace(tmp, out)
    print(text, out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--micro', type=int, default=8, choices=(2, 4, 8, 16))
    p.add_argument('--seed', type=int, default=42, choices=(41, 42, 43))
    a = p.parse_args()
    export(OUT/f'seed{a.seed}-m{a.micro}')
