"""The only extra labels used here are derived from the immutable training annotations."""
import itertools
import zipfile

import numpy as np
import torch

from soda_formal.data import Tiles, boxes_for, require


def extents(meta, sizes, device):
    return torch.tensor([[min(1., (sizes[n][0]-x)/800), min(1., (sizes[n][1]-y)/800)]
                         for n, x, y in meta], dtype=torch.float32, device=device)


class Views(Tiles):
    def __getitem__(self, i):
        image, flags, t, (n, x, y) = super().__getitem__(i)
        b = self.load(n)[1]
        full = b[t['original_row'].numpy()]
        t['full_wh'] = torch.from_numpy(full[:, 2:] - full[:, :2]).float()
        t['source'] = torch.full_like(t['original_row'], int(n))
        return image, flags, t, (n, x, y)

    def blocks(self):
        # Match two tiles from the same image greedily. Use labels for TRAIN order
        # only. Every tile still occurs once before padding, including negatives.
        blocks = []
        with zipfile.ZipFile(self.paths[1]) as labels:
            for n, group in itertools.groupby(range(len(self)), lambda j: self.rows[j][0]):
                ids = list(group)
                b, _ = boxes_for(labels.read(f'labels/train/{n}.txt'), *self.sizes[n])
                xy = np.asarray([self.rows[j][1:] for j in ids])
                seen = ((b[None, :, 2:] > xy[:, None]) &
                        (b[None, :, :2] < xy[:, None] + 800)).all(-1).astype(np.int32)
                shared = seen @ seen.T
                a, c = np.where(np.triu(shared, 1) > 0)
                candidates = sorted((-int(shared[i, j]), ids[i], ids[j]) for i, j in zip(a, c))
                free = set(ids)
                pairs = []
                for _, i, j in candidates:
                    if i in free and j in free:
                        pairs.append([i, j])
                        free.difference_update((i, j))
                blocks.append((pairs, sorted(free)))
        return blocks


def schedule(blocks, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    result, remainder = [], []
    for start in range(0, len(order), 4):
        pairs = []
        for i in order[start:start+4]:
            p, extra = blocks[i]
            pairs.extend(p)
            remainder.extend(extra)
        rng.shuffle(remainder)
        pairs.extend([remainder[i:i+2] for i in range(0, len(remainder)-1, 2)])
        remainder = remainder[len(remainder)//2*2:]
        rng.shuffle(pairs)
        for p in pairs:
            result.extend(p if rng.integers(2) else p[::-1])
    result.extend(remainder)
    require(sorted(result) == list(range(len(result))), 'tile lost or repeated')
    return result + result[:(-len(result)) % 16]


def matches(ts):
    """Indices into the concatenated GT rows. Pairing stays within adjacent views."""
    matched = []
    offset = 0
    for i in range(0, len(ts)-1, 2):
        prev = {}
        for j in (i, i+1):
            t = ts[j]
            for k, key in enumerate(zip(t['source'].tolist(), t['original_row'].tolist())):
                if j == i:
                    prev[key] = offset + k
                elif key in prev:
                    matched.append((prev[key], offset+k))
            offset += len(t['boxes'])
    return matched
