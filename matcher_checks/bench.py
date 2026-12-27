"""Synthetic matcher-only timings including transfer and SciPy. No model updates."""
import argparse
import statistics
import time
import torch

from .reference import WEIGHTS, Dense, HungarianMatcher, fixture


def measure(args, sizes, q, cases, actual=None, offset=0):
    targets = actual if actual is not None else fixture(sizes, q, args.device)[1]
    layers = [fixture(sizes, q, args.device)[0] for _ in range(args.layers)]
    if args.amp:
        for item in layers:
            item['pred_logits'] = item['pred_logits'].bfloat16()

    def match(fn):
        if fn.match_layers is None:
            return [fn(layer, targets)['indices'] for layer in layers]
        return fn.match_layers(layers, targets)

    def synchronize():
        if args.device == 'cuda':
            torch.cuda.synchronize()

    def timed(fn, n):
        synchronize()
        start = time.perf_counter()
        for _ in range(n):
            match(fn)
        synchronize()
        return (time.perf_counter()-start)*1000/n

    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp):
        torch.testing.assert_close(match(cases[0]), match(cases[1]), atol=0, rtol=0)
        times = [[], []]
        peaks = []
        for fn in cases:
            if actual is not None:
                continue
            timed(fn, 5)
            if args.device == 'cuda':
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                timed(fn, 1)
                peaks.append(round((torch.cuda.max_memory_allocated()-base)/2**20, 2))
        for r in range(args.rounds):
            for j in ([0, 1] if (r+offset)%2 == 0 else [1, 0]):
                times[j].append(timed(cases[j], args.iters))
    a, b = map(statistics.median, times)
    if actual is not None:
        return a, b
    n = args.layers*sum(sizes)*q*4/1024
    print(f'B={len(sizes):2d} Q={q:3d} GT={sum(sizes):3d} cost_KiB={len(sizes)*n:.1f}->{n:.1f} '
          f'median_ms={a:.3f}->{b:.3f} ratio={a/b:.2f}x extra_MiB={peaks}', flush=True)


def replay(args, cases):
    # Fixed screen30 order and real annotation boxes. No Images.zip or model needed.
    import zipfile
    import numpy as np
    from aligned30.protocol import data
    from pilot.data import Views, schedule
    from soda_formal.train import IMAGES, LABELS
    from soda_formal.data import boxes_for, crop_target

    sizes, names, _ = data()
    ds = Views(IMAGES, LABELS, sizes, names)
    batches = np.asarray(schedule(ds.blocks(), 43)).reshape(-1, 8)
    sample = np.random.default_rng(42).choice(len(batches), args.screen30, replace=False)
    with zipfile.ZipFile(LABELS) as z:
        def target(index):
            n, x, y = ds.rows[index]
            b, c = boxes_for(z.read(f'labels/train/{n}.txt'), *sizes[n])
            t = crop_target(b, c, *sizes[n], x, y)
            return {key: t[key].to(args.device) for key in ('boxes', 'labels')}

        for q in (250, 500, 600):
            # Exclude setup and first device kernels from timings.
            measure(args, [1]*8, q, cases, fixture([1]*8, q, args.device)[1])
            samples = []
            for j, idx in enumerate(sample):
                gt = [target(k) for k in batches[idx]]
                lengths = [len(t['boxes']) for t in gt]
                samples.append(measure(args, lengths, q, cases, gt, j))
            a, b = np.mean(samples, axis=0)
            print(f'screen30 B=8 Q={q} batches={len(samples)} mean_ms={a:.3f}->{b:.3f} '
                  f'ratio={a/b:.2f}x', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--amp', action='store_true')
    p.add_argument('--layers', type=int, default=5)
    p.add_argument('--screen30', type=int, default=0, help='number of real label batches, synthetic predictions')
    p.add_argument('--iters', type=int, default=20)
    p.add_argument('--rounds', type=int, default=7)
    a = p.parse_args()
    if min(a.iters, a.rounds, a.layers) < 1 or a.amp and a.device != 'cuda':
        p.error('use positive counts and CUDA for AMP')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    print(torch.__version__, torch.cuda.get_device_name() if a.device == 'cuda' else 'CPU', vars(a))
    cases = [cls(WEIGHTS, use_focal_loss=True) for cls in (Dense, HungarianMatcher)]
    if a.screen30:
        if not 1 <= a.screen30 <= 9096:
            p.error('choose up to 9096 batches')
        return replay(a, cases)
    for sizes, q in (([0]*8, 250), ([3, 0], 250), ([0, 0, 0, 5, 0, 0, 0, 1], 250),
                     ([0, 3, 10, 1, 6, 0, 8, 4], 500), ([0, 3, 0, 1, 0, 0, 8, 4], 600), ([12]*8, 500), ([12]*16, 500)):
        measure(a, sizes, q, cases)


if __name__ == '__main__':
    main()
