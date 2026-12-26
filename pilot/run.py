"""Explicit probe and run entry points. No implicit training or external upload."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import torch
import torchvision

from aligned30.checkpoints import snapshot
from aligned30.protocol import data, SPLIT, STEPS, read, code
from soda_formal.data import digest, require, IMAGE_HASH
from soda_formal.guard import ROOT
from soda_formal.model import PRETRAIN_SHA
from soda_formal.train import PRE, IMAGES, LABELS, save, restore, write_json, make_loader
from .data import Views, schedule
from .engine import build, probe, update
from .evaluate import evaluate
from .model import ARMS

DEFAULT = ['BUTR', 'Guide', 'Scale', 'Fixed', 'Adapt']
OUT = Path(os.environ.get('PILOT_OUT', ROOT/'pilot30')).resolve()


def version():
    base = Path(__file__).resolve().parent
    files = [base/name for name in ('run.py', 'engine.py', 'evaluate.py', 'model.py', 'scale.py', 'data.py')]
    return hashlib.sha256(code().encode()+b''.join(p.read_bytes().replace(b'\r\n', b'\n') for p in files)).hexdigest()


def config(a, gpu):
    return dict(code=version(), seed=a.seed, micro=a.micro, effective=16, train=3344,
                tiles=72760, validation=512, val_tiles=11136, split=SPLIT, images=IMAGE_HASH,
                pretrained=PRETRAIN_SHA, torch=str(torch.__version__), tv=str(torchvision.__version__),
                gpu=gpu, protocol='pilot30-v1; fixed-order pairs; 800/650; fastdev512 converted; no EMA')


def check_files():
    for p, sha in ((PRE, PRETRAIN_SHA), (IMAGES, IMAGE_HASH)):
        require(p.is_file(), f'missing {p} (set absolute SODA_WEIGHTS and SODA_IMAGES)')
        print('VERIFY', p, p.stat().st_size, flush=True)
        require(digest(p) == sha, f'invalid file: {p}')


def epoch_run(a, arm, epoch, cfg, train, val, order, root, deadline):
    folder = root/arm
    dest = folder/f'e{epoch}'
    dest.mkdir(parents=True, exist_ok=True)
    key = dict(cfg, arm=arm)
    first = STEPS*(epoch-1)
    last, snap, done = folder/'last.pt', folder/f'epoch-{epoch:02d}.pt', dest/'done.json'
    if done.exists():
        prev = read(done)
        require(prev['config'] == key and prev['step'] == first+STEPS and snap.exists(),
                f'cannot reuse incompatible/incomplete {done}')
        require(all((dest/f'predictions_{g}.json').is_file() for g in prev['metrics']), 'missing predictions')
        print('SKIP', arm, epoch, flush=True)
        return True
    if time.monotonic() >= deadline:
        return False
    require(shutil.disk_usage(root).free > 2*2**30, 'disk <2 GiB')
    state = build(arm, PRE, a.seed, 'cuda')
    model, _, opt = state
    previous = folder/f'epoch-{epoch-1:02d}.pt'
    src = next((p for p in (snap, last, previous) if p.is_file()), None)
    step = restore(src, model, opt, key, 'cuda') if src else 0
    require(first <= step <= first+STEPS, 'epoch mismatch, refusing to overwrite')
    torch.cuda.reset_peak_memory_stats()
    print('TRAIN', arm, 'epoch', epoch, 'step', step, flush=True)
    tic = time.monotonic()
    start = step
    path = folder/'progress.json'
    progress = read(path) if path.exists() else {}
    continuing = progress.get('epoch') == epoch and progress.get('step') == step
    seconds = progress['train_seconds'] if continuing else 0.
    links = progress['matched_rows'] if continuing else 0
    for batch in make_loader(train, order[(step-first)*16:], a.workers, 16):
        record = update(state, batch, train.sizes, a.micro, step)
        links += record['links']
        step += 1
        stop = time.monotonic() >= deadline
        if stop or step % 100 == 0 or step == first+STEPS:
            save(last, model, opt, key, step, 'cuda')
            elapsed = time.monotonic()-tic
            progress = dict(arm=arm, epoch=epoch, step=step, train_seconds=seconds+elapsed,
                            matched_rows=links, s_per_step=elapsed/(step-start), **record)
            write_json(path, progress)
            print('UPDATE', json.dumps(progress), flush=True)
        if stop and step != first+STEPS:
            return False
    require(step == first+STEPS, 'short epoch')
    if not snap.exists():
        snapshot(last, epoch)
    if time.monotonic() >= deadline:
        return False
    tic = time.monotonic()
    report = evaluate(model, val, a.micro, a.workers, dest)
    report.update(config=key, epoch=epoch, step=step, eval_seconds=time.monotonic()-tic,
                  train_seconds=progress.get('train_seconds') if progress.get('step') == step else None,
                  peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                  params=sum(p.numel() for p in model.parameters()))
    write_json(done, report)
    print('DONE', arm, epoch, report['metrics'], flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['probe', 'run'])
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=DEFAULT)
    parser.add_argument('--seed', type=int, choices=[41, 42, 43], default=42)
    parser.add_argument('--micro', type=int, choices=[2, 4, 8, 16], default=8)
    parser.add_argument('--workers', type=int, choices=range(9), default=4)
    parser.add_argument('--steps', type=int, default=24, help='timed updates per calibration')
    parser.add_argument('--through', type=int, choices=range(1, 6), default=3)
    parser.add_argument('--hours', type=float, help='soft stop, checked between updates and before evaluation')
    a = parser.parse_args()
    require(len(set(a.arms)) == len(a.arms) and 8 <= a.steps <= 128, 'duplicate arms or invalid steps')
    require(a.hours is None or (a.hours > 0 and a.action == 'run'), '--hours requires run and positive value')
    deadline = time.monotonic()+a.hours*3600 if a.hours else float('inf')
    import fcntl
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT/'pilot.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), 'select one BF16 CUDA GPU')
    free, total = torch.cuda.mem_get_info()
    require(free > .85*total, 'GPU already occupied; use an idle GPU')
    torch.cuda.set_per_process_memory_fraction(.90)
    torch.set_num_threads(2)
    if a.workers and Path('/dev/shm').exists():
        require(shutil.disk_usage('/dev/shm').free >= (a.workers+2)*40*2**20, 'increase /dev/shm or use --workers 0')
    check_files()
    cfg = config(a, torch.cuda.get_device_name())
    print('CONFIG', json.dumps(cfg), 'OUT', str(OUT), flush=True)
    sizes, tr, va = data()
    train, val = [Views(IMAGES, LABELS, sizes, names) for names in (tr, va)]
    blocks = train.blocks()
    require(len(train) == 72760 and len(val) == 11136, 'split mismatch')
    root = OUT/f'seed{a.seed}-m{a.micro}'
    root.mkdir(parents=True, exist_ok=True)
    first = schedule(blocks, a.seed+1)
    probes = []
    for arm in a.arms:
        if time.monotonic() >= deadline:
            print('PAUSE before calibration')
            return
        probe_file = root/f'probe_{arm}.json'
        old = read(probe_file) if probe_file.exists() else {}
        tag = dict(cfg, arm=arm, workers=a.workers, steps=a.steps)
        if a.action == 'run' and old.get('key') == tag and old['headroom_ok']:
            record = old
        else:
            record = probe(build(arm, PRE, a.seed, 'cuda'), train, val, first, a.workers, a.micro, a.steps)
            record['key'] = tag
            write_json(probe_file, record)
            gc.collect()
            torch.cuda.empty_cache()
        print('PROBE', arm, json.dumps(record), flush=True)
        probes.append(record)
    low, high = [sum(r['planning_minutes'][i] for r in probes)*a.through/60 for i in (0, 1)]
    print('FROM_SCRATCH_HOURS', round(low, 2), round(high, 2), 'epochs', a.through, flush=True)
    require(all(r['headroom_ok'] for r in probes), 'insufficient headroom; reduce --micro for ALL arms')
    if a.action == 'probe':
        print('PROBE ONLY. No formal checkpoints. No training queue started.')
        return
    for e in range(1, a.through+1):
        order = schedule(blocks, a.seed+e)
        require(len(order) == 16*STEPS, 'invalid epoch order')
        for arm in a.arms:
            if not epoch_run(a, arm, e, cfg, train, val, order, root, deadline):
                print('PAUSE', arm, e, 'repeat the same run command to resume')
                return
            gc.collect()
            torch.cuda.empty_cache()
    print('COMPLETE', a.arms, a.through)


if __name__ == '__main__':
    main()
