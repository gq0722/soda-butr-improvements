"""Paired image-level bootstrap. Read archived predictions only, no GPU training."""
import argparse
import json

import numpy as np

from aligned30.paired import ap, events, ground_truth
from aligned30.protocol import STEPS, read
from soda_formal.data import require
from soda_formal.train import write_json
from .model import ARMS
from .run import OUT


def paired(gt, rows, draws):
    n = len(gt['images'])
    ones = np.ones(n, dtype=int)
    weights = np.random.default_rng(20261223).multinomial(n, np.full(n, 1/n), draws)
    samples, report = [], dict(draws=draws, images=n, diagnostics={})
    for key, metrics, det in rows:
        diag = {}
        dataset = events(gt, det, diag)
        report['diagnostics'][key] = diag
        for cats, name in zip(dataset, ('AP', 'APeS')):
            require(abs(ap(cats, ones)-metrics[name]) < .001, 'failed COCO replay '+key+' '+name)
        samples.append(dataset)
    for k, name in enumerate(('AP', 'APeS')):
        x = samples[0][k]
        def contrast(w):
            values = [ap(row[k], w) for row in samples]
            total = values[0]-values[1]
            if len(values) == 4:
                total -= values[2]-values[3]
            return total
        vals = np.asarray([contrast(w) for w in weights])
        valid = vals[np.isfinite(vals)]
        require(len(valid) >= .95*draws, 'too many missing-class draws')
        report[name] = dict(delta=contrast(ones), classes=len(x), valid=len(valid),
                            interval95=np.percentile(valid, [2.5, 97.5]).tolist())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', choices=ARMS, nargs='?')
    parser.add_argument('right', choices=ARMS, nargs='?')
    parser.add_argument('--interaction', action='store_true')
    parser.add_argument('--groups', nargs=2, choices=['A', 'S', 'L'], default=['A', 'A'])
    parser.add_argument('--micro', type=int, choices=[2, 4, 8, 16], default=8)
    parser.add_argument('--epoch', type=int, default=3, choices=range(1, 6))
    parser.add_argument('--seed', type=int, choices=[41, 42, 43], default=42)
    parser.add_argument('--draws', type=int, default=1000)
    a = parser.parse_args()
    require(1000 <= a.draws <= 10000, 'select 1000 to 10000 draws')
    if a.interaction:
        require(a.left is None and a.right is None and a.groups == ['A', 'A'], 'interaction uses four A groups')
        design = [(arm, 'A') for arm in ('Adapt', 'Fixed', 'Blind', 'FixedBlind')]
    else:
        require(a.left and a.right and (a.left == a.right) != (a.groups[0] == a.groups[1]),
                'specify two arms and vary one factor at a time')
        design = list(zip((a.left, a.right), a.groups))
    root = OUT/f'seed{a.seed}-m{a.micro}'
    items, configs = [], []
    for arm, g in design:
        base = root/arm/f'e{a.epoch}'
        record = read(base/'done.json')
        cfg = record['config'].copy()
        require(cfg.pop('arm') == arm and cfg['micro'] == a.micro and cfg['seed'] == a.seed and
                record['step'] == a.epoch*STEPS and record['images'] == 512 and record['tiles'] == 11136,
                'incomplete or mismatched comparison')
        configs.append(cfg)
        items.append((arm+'-'+g, record['metrics'][g], read(base/f'predictions_{g}.json')))
    require(configs[0] == configs[1], 'protocol, software or GPU mismatch')
    report = paired(ground_truth(), items, a.draws)
    contrast = ('(Adapt-Fixed)-(Blind-FixedBlind)' if a.interaction
                else items[0][0]+' minus '+items[1][0])
    report.update(contrast=contrast, epoch=a.epoch, config=configs[0])
    name = f"paired_e{a.epoch}_{'_'.join(row[0] for row in items)}_{a.draws}.json"
    write_json(root/name, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
