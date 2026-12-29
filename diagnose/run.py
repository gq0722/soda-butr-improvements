"""Read one frozen Adapt checkpoint, reproduce e5, then vary only sampling at inference."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import torchvision

# Import first. The model registry installs faster_coco_eval globally. AP replay
# uses that same training backend, but paired matching requires COCOeval.evalImgs.
from aligned30.paired import ground_truth
from aligned30.protocol import data, read
from pilot.data import Views
from pilot.evaluate import infer, fuse
from pilot.model import Pilot
from pilot.run import version
from soda_formal.data import digest, require, IMAGE_HASH
from soda_formal.evaluate import metrics
from soda_formal.train import IMAGES, LABELS, make_loader, write_json
from .audit import Audit
from .readout import FrozenReadout, MODES
from .stats import bootstrap, differences, recall_curve
from .report import export


HERE = Path(__file__).resolve().parent
REFERENCE = read(HERE/'reference.json')
DRAWS = 1000


def validate_record(record, arm='Adapt'):
    expected = dict(REFERENCE['config'], arm=arm)
    require(record['config'] == expected and record['epoch'] == 5 and record['step'] == 22740,
            'expected packed e5, seed42, m8: '+arm)
    require(record['images'] == 512 and record['tiles'] == 11136, 'wrong validation set')
    compare_metrics(record['metrics'], REFERENCE['metrics'][arm], 1e-6)


def compare_metrics(actual, reference, tolerance):
    for group in reference:
        for key in ('AP', 'APeS', 'AP50', 'AP75', 'classes'):
            new = np.asarray(actual[group][key], dtype=float)
            old = np.asarray(reference[group][key], dtype=float)
            require(new.shape == old.shape and np.all(np.isfinite(new)) and
                    np.all(np.abs(new-old) <= tolerance),
                    f'replay discrepancy {group} {key}: {new} vs {old}, tolerance={tolerance}')


def load_frozen(checkpoint, config):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    require(state['step'] == 22740 and state['config'] == config, 'wrong checkpoint or step')
    model = Pilot('Adapt', weights=None)
    model.load_state_dict(state['model'], strict=True)
    model.interact = FrozenReadout(model.interact)
    return model.requires_grad_(False).eval()


def roots(source, out):
    source, out = source.resolve(), out.resolve()
    require(source.is_dir() and (source/'Adapt'/'epoch-05.pt').is_file(),
            'set --source to the original PILOT_OUT/seed42-m8 containing Adapt/epoch-05.pt')
    require(not out.is_relative_to(source) and not source.is_relative_to(out),
            'output and original experiment must be separate')
    return source, out


@torch.no_grad()
def evaluate(model, ds, workers, mode, dest, gt, device='cuda'):
    audit = Audit()
    model.interact.mode = mode
    results = {'A': [], 'S': []}
    total = 0
    queries = Counter()
    def stream():
        for batch in make_loader(ds, range(len(ds)), workers, 8):
            raw = infer(model, batch, ds.sizes, device)
            queries[str(raw.shape[1])] += len(raw)
            # Only after the frozen prediction can labels be consumed for diagnostics.
            audit.add(model.interact.maps, batch[2])
            model.interact.maps = None
            for (n, x, y), rows in zip(batch[-1], raw):
                w, h = ds.sizes[n]
                rows[:, :4] += rows.new_tensor([x, y, x, y])
                rows[:, :4:2].clamp_(0, w)
                rows[:, 1:4:2].clamp_(0, h)
                ok = (rows[:, 4] >= .02) & (rows[:, 2:4] > rows[:, :2]).all(1)
                yield n, (x, y), rows[ok]
    for n, parts in itertools.groupby(stream(), lambda item: item[0]):
        require(n == ds.names[total], 'evaluation order')
        total += 1
        _, coords, groups = zip(*parts)
        sets, _ = fuse(groups, coords, *ds.sizes[n], False)
        for key in results:
            results[key].extend(dict(row, image_id=int(n)) for row in sets[key])
    require(total == len(ds.names) == len(gt['images']), 'incomplete evaluation')
    # Keep raw A for statistical replay locally. No raw detections in the export.
    pred = dest/'predictions_A.json'
    tmp = pred.with_suffix('.partial')
    tmp.write_text(json.dumps(results['A'], separators=(',', ':'), allow_nan=False), encoding='utf8')
    os.replace(tmp, pred)
    return dict(images=total, tiles=len(ds), query_counts_by_tile=dict(queries),
                audit=audit.finish(), prediction_sha=digest(pred),
                metrics={k: metrics(gt, det) for k, det in results.items()})


def check_legacy(report):
    # Fail closed before evaluating any counterfactual. Units are AP points on 0..100.
    compare_metrics(report['metrics'], REFERENCE['metrics']['Adapt'], .02)
    require(report['images'] == 512 and report['tiles'] == 11136, 'incomplete legacy replay')


def infer_all(source, out, ds, gt, run_id, workers):
    model = None
    reports = {}
    for mode in MODES:
        folder = out/mode
        folder.mkdir(exist_ok=True)
        done = folder/'complete.json'
        pred = folder/'predictions_A.json'
        if done.exists():
            report = read(done)
            require(report['run'] == run_id and report['mode'] == mode, 'different cached experiment')
            require(pred.is_file() and digest(pred) == report['prediction_sha'], 'bad cached predictions')
            print('RESUME', mode, flush=True)
        else:
            if model is None:
                model = load_frozen(source/'Adapt'/'epoch-05.pt', REFERENCE['config']).cuda()
            torch.cuda.reset_peak_memory_stats()
            tic = time.monotonic()
            print('EVAL', mode, flush=True)
            report = evaluate(model, ds, workers, mode, folder, gt)
            report.update(run=run_id, mode=mode, seconds=time.monotonic()-tic,
                          peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
            if mode == 'legacy':
                write_json(folder/'replay_check.json', report)
                check_legacy(report)
            write_json(done, report)
        if mode == 'legacy':
            check_legacy(report)
        print('VERIFIED', mode, report['metrics']['A'], flush=True)
        reports[mode] = report
    return reports


def statistics(source, out, reports, gt):
    n = len(gt['images'])
    rng = np.random.default_rng(20261223)
    weights = rng.multinomial(n, np.full(n, 1/n), DRAWS)
    tables, curves, selected = {}, {}, {}
    for mode in MODES:
        folder = out/mode
        pred = folder/'predictions_A.json'
        cached = folder/'statistics.json'
        key = dict(run=reports[mode]['run'], mode=mode, sha=reports[mode]['prediction_sha'])
        selected[mode] = reports[mode]['metrics']['A']
        if not cached.exists():
            print('BOOTSTRAP', mode, DRAWS, flush=True)
            det = read(pred)
            points = recall_curve(gt, det)
            reps, operating = bootstrap(gt, det, selected[mode], weights)
            write_json(cached, dict(key=key, curve=points, fixed=operating,
                                  draws=[[float(x) if np.isfinite(x) else None for x in row] for row in reps]))
            del det
        row = read(cached)
        require(row['key'] == key, 'stale bootstrap cache')
        tables[mode] = np.asarray(row['draws'], dtype=np.float64)
        require(tables[mode].shape == (2, DRAWS), 'invalid bootstrap shape')
        curves[mode] = row['curve']
        reports[mode]['fixed_threshold'] = row['fixed']
    missing = []
    for arm in ('BUTR', 'Guide', 'Fixed'):
        folder = source/arm/'e5'
        path = folder/'predictions_A.json'
        if not path.is_file() or not (folder/'done.json').is_file():
            missing.append(arm)
            continue
        validate_record(read(folder/'done.json'), arm)
        det = read(path)
        compare_metrics({'A': metrics(gt, det)}, {'A': REFERENCE['metrics'][arm]['A']}, .001)
        curves[arm] = recall_curve(gt, det)
    return dict(reports=reports, pairs=differences(tables, selected), curves=curves,
                missing_optional_curves=missing, reference=REFERENCE['commit'], draws=DRAWS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path, help='original seed42-m8 directory')
    parser.add_argument('--out', type=Path, default=HERE.parent/'.soda-screen30'/'diagnostics-e5')
    parser.add_argument('--workers', type=int, choices=range(9), default=4)
    args = parser.parse_args()
    source, out = roots(args.source, args.out)
    cfg = REFERENCE['config']
    require(version() == cfg['code'], 'training source changed')
    validate_record(read(source/'Adapt'/'e5'/'done.json'))
    require(str(torch.__version__) == cfg['torch'] and str(torchvision.__version__) == cfg['tv'],
            'use original torch and torchvision environment')
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), 'select one BF16 GPU')
    require(torch.cuda.get_device_name() == cfg['gpu'], 'use original 4090 for this comparison')
    require(torch.cuda.mem_get_info()[0] >= 12*2**30, 'less than 12 GiB free, retry when idle')
    torch.cuda.set_per_process_memory_fraction(.75)
    torch.set_num_threads(2)
    import fcntl
    out.mkdir(parents=True, exist_ok=True)
    with (out/'diagnostics.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(shutil.disk_usage(out).free > 3*2**30, 'reserve 3 GiB on the output drive')
        require(IMAGES.is_file() and digest(IMAGES) == IMAGE_HASH, 'invalid SODA_IMAGES')
        sizes, _, names = data()
        ds = Views(IMAGES, LABELS, sizes, names)
        require(len(ds) == 11136 and len(names) == 512, 'unexpected split')
        files = [*sorted(HERE.glob('*.py')), HERE/'reference.json']
        script_sha = hashlib.sha256(b''.join(p.read_bytes().replace(b'\r\n', b'\n') for p in files)).hexdigest()
        checkpoint = source/'Adapt'/'epoch-05.pt'
        key = dict(code=script_sha, checkpoint=digest(checkpoint), reference=REFERENCE['commit'])
        print('START', key, 'OUT', out, flush=True)
        gt = ground_truth()
        reports = infer_all(source, out, ds, gt, key, args.workers)
        torch.cuda.empty_cache()
        summary = statistics(source, out, reports, gt)
        require(digest(checkpoint) == key['checkpoint'], 'checkpoint changed during evaluation')
        export(out, summary)
        print('DIAGNOSTICS_E5_DONE', out/'export', flush=True)


if __name__ == '__main__':
    main()
