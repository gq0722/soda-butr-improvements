"""Fixed spatial groups. No ranking, label access or extra crops when grouping."""

from itertools import groupby
import hashlib
import json
import numpy as np
import torch
from pilot.data import Views
from soda_formal.data import require, origins

MICRO = 8
EFFECTIVE = 16


def order_rows(rows, sizes):
    # Pair rows/columns starting at the far edge (the final crop may overlap a lot).
    # No instance, pixel, prediction, or score is used. Keep all original tiles.
    output = []
    for name, group in groupby(rows, key=lambda t: t[0]):
        wi, hi = sizes[name]
        xs = {x: i for i, x in enumerate(reversed(origins(wi)))}
        ys = {y: i for i, y in enumerate(reversed(origins(hi)))}

        def key(t):
            i, j = xs[t[1]], ys[t[2]]
            return j // 2, i // 2, j % 2, i % 2

        output.extend(sorted(group, key=key))
    require(
        sorted(output) == sorted(rows) and len(set(output)) == len(output),
        "unexpected tile duplication",
    )
    return output


class StudyViews(Views):
    def __init__(self, images, labels, sizes, names):
        super().__init__(images, labels, sizes, names)
        self.rows = order_rows(self.rows, sizes)
        require(
            len(self.rows) % MICRO == 0,
            "check the fixed split before forming spatial groups",
        )
        self.order_sha = hashlib.sha256(
            json.dumps(self.rows, separators=(",", ":")).encode()
        ).hexdigest()

    def __getitem__(self, i):
        image, _, target, mark = super().__getitem__(i)
        name, x, y = mark
        # The standard pilot interface's second argument now contains only source geometry.
        return image, torch.tensor([int(name), x, y], dtype=torch.long), target, mark


def order(n, seed, epoch):
    require(n > 0 and n % MICRO == 0, "incomplete spatial group")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), 80106]))
    ids = rng.permutation(n // MICRO)
    seq = (ids[:, None] * MICRO + np.arange(MICRO)).reshape(-1).tolist()
    return seq + seq[: (-n) % EFFECTIVE]


def coverage(ds):
    """Reproducible label-only audit AFTER group formation. No used-as-input statistics."""
    from zipfile import ZipFile
    from soda_formal.data import boxes_for

    totals = dict(
        images=len(ds.names),
        tiles=len(ds),
        empty=0,
        all_instances=0,
        tiny_views=0,
        paired_tiny_views=0,
        cut_tiny_views=0,
        paired_cut_tiny_views=0,
        paired_center_visible=0,
        tiny_boxes=0,
        center_visible_boxes=0,
    )
    with ZipFile(ds.paths[1]) as labels:
        for name, grp in groupby(enumerate(ds.rows), key=lambda t: t[1][0]):
            ids, locs = zip(*list(grp))
            boxes, _ = boxes_for(
                labels.read(f"labels/train/{name}.txt"), *ds.sizes[name]
            )
            wh = boxes[:, 2:] - boxes[:, :2]
            tiny = wh.prod(1) <= 144
            offsets = np.array([[x, y] for _, x, y in locs])
            clipped = np.clip(
                boxes[None, :, :] - np.tile(offsets, (1, 2))[:, None, :], 0, 800
            )
            sizes = clipped[:, :, 2:] - clipped[:, :, :2]
            inside = (sizes > 0).all(2)
            center = (clipped[:, :, 2:] + clipped[:, :, :2]) * 0.5 + offsets[:, None, :]
            centers_visible = (
                ((center[None] - offsets[:, None, None, :]) >= 0)
                & ((center[None] - offsets[:, None, None, :]) < 800)
            ).all(-1)
            bucket = np.asarray(ids) // MICRO
            peers = (bucket[:, None] == bucket[None]) & ~np.eye(len(bucket), dtype=bool)
            has = (peers.astype(int) @ inside) > 0
            valid_center = (centers_visible & peers[:, :, None]).any(0)
            view = inside & tiny
            cut = view & (sizes != wh).any(2)
            for k, v in dict(
                empty=~inside.any(1),
                all_instances=inside,
                tiny_views=view,
                paired_tiny_views=view & has,
                cut_tiny_views=cut,
                paired_cut_tiny_views=cut & has,
                paired_center_visible=view & valid_center,
                tiny_boxes=tiny,
                center_visible_boxes=(view & valid_center).any(0),
            ).items():
                totals[k] += int(v.sum())
    return totals
