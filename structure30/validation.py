"""Pre-registered larger validation. Converted labels, not the official test protocol.
Persist aligned chunks locally so a restart never changes peer groups or source IDs.
"""

from collections import OrderedDict
import hashlib
import io
from itertools import groupby
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from aligned30.paired import ap, events
from choice.prior import weights
from choice.protocol import verify_epoch, immutable
from choice.train import release
from cross_tile_geometry import apply_group_and_nms
from diagnose.stats import recall_curve
from pilot.evaluate import infer
from soda_formal.data import Tiles, boxes_for, digest, require, manifests
from soda_formal.evaluate import metrics
from soda_formal.train import IMAGES, LABELS, make_loader, write_json
from .data import order_rows, MICRO
from .plan import SEEDS, protocol, read, val_arms
from .stats import DESIGN, averages, matched, strata, tiny_hits
from .train import WORKERS, root_for, load_eval

SIZE_HASH = "c958ed96eb26fabf5251f14e71c34603b963caae1873b632aff4bf2204fee40e"
TOTAL = 109126
CHUNK = 4096


def checksum(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def names_for(labels=LABELS):
    train, _ = manifests(labels)
    with ZipFile(labels) as z:
        keys = sorted(
            Path(k).stem
            for k in z.namelist()
            if k.startswith("labels/val/") and k.endswith(".txt")
        )
    require(
        len(set(keys)) == len(keys) == 5017 and not set(keys) & set(train),
        "validation split changed",
    )
    return keys


def label_data(names, sizes, labels=LABELS):
    require(checksum(sizes) == SIZE_HASH, "wrong validation geometry")
    gt = dict(
        images=[],
        annotations=[],
        info={},
        categories=[dict(id=k, name=str(k)) for k in range(1, 10)],
    )
    with ZipFile(labels) as z:
        for n in names:
            w, h = sizes[n]
            gt["images"].append(dict(id=int(n), width=w, height=h))
            b, c = boxes_for(z.read("labels/val/" + n + ".txt"), w, h)
            for (left, t, r, d), cat in zip(b.tolist(), c.tolist()):
                gt["annotations"].append(
                    dict(
                        id=len(gt["annotations"]) + 1,
                        image_id=int(n),
                        category_id=cat + 1,
                        area=(r - left) * (d - t),
                        iscrowd=0,
                        bbox=[left, t, r - left, d - t],
                    )
                )
    require(
        len(gt["annotations"]) == 56050
        and sum(a["area"] <= 144 for a in gt["annotations"]) == 5266,
        "wrong validation labels",
    )
    return gt


class Val5017(Tiles):
    def __init__(self, images, sizes, names):
        super().__init__(images, None, sizes, names)
        self.rows = order_rows(self.rows, sizes)

    def __getitem__(self, i):
        name, x, y = self.rows[i]
        if self.pid != os.getpid():
            self.images = ZipFile(self.paths[0])
            self.cache = OrderedDict()
            self.pid = os.getpid()
        if name not in self.cache:
            with Image.open(io.BytesIO(self.images.read(name + ".jpg"))) as im:
                require(im.size == tuple(self.sizes[name]), "wrong image size")
                self.cache[name] = im.convert("RGB")
            if len(self.cache) > 3:
                self.cache.popitem(last=False)
        patch = np.array(self.cache[name].crop((x, y, x + 800, y + 800)))
        return (
            torch.from_numpy(patch).permute(2, 0, 1),
            torch.tensor([int(name), x, y]),
            {},
            (name, x, y),
        )


def dataset(root, clock):
    path = root / "sizes.json"
    names = names_for()
    if not path.exists():
        sizes = {}
        with ZipFile(IMAGES) as z:
            for j, n in enumerate(names):
                if j % 128 == 0:
                    clock.guard(60)
                with z.open(n + ".jpg") as fp, Image.open(fp) as im:
                    sizes[n] = list(im.size)
        require(checksum(sizes) == SIZE_HASH, "unexpected dimensions")
        write_json(path, sizes)
    sizes = read(path)
    gt = label_data(names, sizes)
    ds = Val5017(IMAGES, sizes, names)
    require(len(ds) == TOTAL, "validation tile count")
    return ds, gt


def ranges(rows, limit=CHUNK):
    # Each interval starts at a global microbatch boundary. If an image is split
    # across adjacent chunks, NMS is delayed until the entire image is available.
    require(limit % MICRO == 0, "bad validation chunk")
    return [
        (start, min(start + limit, len(rows))) for start in range(0, len(rows), limit)
    ]


def write_chunk(path, start, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as fp:
        np.savez(
            fp,
            start=np.int64(start),
            counts=np.asarray([len(r) for r in rows], dtype=np.int32),
            detections=torch.cat(rows, 0).numpy(),
        )
    os.replace(temp, path)
    write_json(
        path.with_suffix(".json"), dict(start=start, n=len(rows), sha=digest(path))
    )


def check_chunk(path, start, end):
    meta = read(path.with_suffix(".json"))
    require(
        meta == dict(start=start, n=end - start, sha=digest(path)),
        "bad local prediction chunk",
    )


@torch.no_grad()
def predict(dest, ds, model, clock, device="cuda", workers=WORKERS):
    model.eval()
    chunks = ranges(ds.rows)
    first = None
    for start, end in chunks:
        path = dest / f"v-{start}.npz"
        if path.with_suffix(".json").exists():
            check_chunk(path, start, end)
            require(first is None, "non-contiguous validation resume")
        elif first is None:
            first = start
    if first is None:
        return
    data = iter(make_loader(ds, range(first, len(ds)), workers, MICRO))
    for start, end in chunks:
        if start < first:
            continue
        clock.guard(120)
        rows = []
        for i in range(start, end, MICRO):
            batch = next(data)
            raw = infer(model, batch, ds.sizes, device)
            for j, ((n, x, y), v) in enumerate(zip(batch[-1], raw)):
                require((n, x, y) == ds.rows[i + j], "unexpected validation order")
                w, h = ds.sizes[n]
                v[:, :4] += v.new_tensor([x, y, x, y])
                v[:, 0:4:2].clamp_(0, w)
                v[:, 1:4:2].clamp_(0, h)
                ok = (v[:, 4] >= 0.02) & (v[:, 2:4] > v[:, :2]).all(1)
                rows.append(v[ok, :6])
            if (i - start) % 1024 == 0:
                clock.guard(60)
        require(len(rows) == end - start, "short validation chunk")
        write_chunk(dest / f"v-{start}.npz", start, rows)
        print("VAL5017_TILES", dest.name, end, len(ds))


def merge(dest, ds, clock):
    def stream():
        for start, end in ranges(ds.rows):
            clock.guard(60)
            path = dest / f"v-{start}.npz"
            check_chunk(path, start, end)
            with np.load(path, allow_pickle=False) as obj:
                count = obj["counts"]
                rows = torch.from_numpy(obj["detections"])
                require(
                    len(count) == end - start
                    and int(obj["start"]) == start
                    and sum(count) == len(rows),
                    "bad chunk",
                )
                for i, part in enumerate(torch.split(rows, count.tolist())):
                    yield ds.rows[start + i][0], part

    seen = []
    detections = []
    for name, parts in groupby(stream(), key=lambda r: r[0]):
        boxes = torch.cat([part for _, part in parts], 0)
        results = apply_group_and_nms(boxes, [], "A", None, *ds.sizes[name])
        detections.extend(dict(r, image_id=int(name)) for r in results)
        seen.append(name)
    require(seen == ds.names, "image order")
    return detections


def bootstrap_large(gt, det, observed, counts, clock):
    # Use the same paired COCO sufficient statistics as fastdev. Unlike 512,
    # the valid-draw count must be measured again on this split.
    cats = events(gt, det)
    ones = np.ones(len(gt["images"]), dtype=np.int64)
    out = []
    for key, tables in zip(("AP", "APeS"), cats):
        require(
            abs(ap(tables, ones) - observed[key]) < 0.001,
            "validation COCO replay failed",
        )
        values = []
        for i, w in enumerate(counts):
            if not i % 50:
                clock.guard(60)
            score = ap(tables, w)
            values.append(float(score) if np.isfinite(score) else None)
        out.append(values)
    return out


def key_for(out, seed, arm):
    base = arm.removesuffix("_off")
    entry = verify_epoch(root_for(out, seed), base, 5, protocol(seed))
    return entry, dict(
        seed=seed,
        arm=arm,
        epoch=5,
        study=protocol(seed)["study"],
        geometry=SIZE_HASH,
        snapshot_sha256=entry["snapshot_sha256"],
    )


def evaluate_one(out, dest, seed, arm, ds, gt, bins, counts, clock):
    entry, key = key_for(out, seed, arm)
    dest.mkdir(parents=True, exist_ok=True)
    immutable(dest / "key.json", key)
    path = dest / "done.json"
    if path.is_file():
        load_one(dest, key)
        return
    clock.guard(180)
    start = time.monotonic()
    base = arm.removesuffix("_off")
    model = load_eval(base, seed, entry, root_for(out, seed) / base / "epoch-05.pt")
    model.intervention = "off" if arm.endswith("_off") else None
    predict(dest, ds, model, clock)
    del model
    release()
    clock.guard(300)
    det = merge(dest, ds, clock)
    prediction_hash = hashlib.sha256()
    for r in det:
        prediction_hash.update(
            json.dumps(
                r, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
            + b"\n"
        )
    score = metrics(gt, det)
    curve = recall_curve(gt, det)
    hits = tiny_hits(gt, det, curve["20"])
    if hits is not None:
        require(hits <= set.union(*bins.values()), "wrong large tiny strata")
    draws = bootstrap_large(gt, det, score, counts, clock)
    private = dest / "local.json"
    write_json(
        private, dict(hits=sorted(hits) if hits is not None else None, draws=draws)
    )
    write_json(
        path,
        dict(
            key=key,
            metrics=score,
            curves=curve,
            images=len(ds.names),
            tiles=len(ds),
            local_sha256=digest(private),
            prediction_sha256=prediction_hash.hexdigest(),
            final_session_seconds=time.monotonic() - start,
            recall20={
                k: dict(n=len(ids), hit=len(hits & ids) if hits is not None else None)
                for k, ids in bins.items()
            },
        ),
    )
    print("VAL5017_DONE", seed, arm, score)


def load_one(dest, key):
    row = read(dest / "done.json")
    require(
        row["key"] == key
        and row["images"] == 5017
        and row["tiles"] == TOTAL
        and digest(dest / "local.json") == row["local_sha256"],
        "larger validation integrity",
    )
    raw = read(dest / "local.json")
    draws = np.asarray(raw["draws"], dtype=float)
    require(draws.shape == (2, 1000), "wrong draw count")
    return row, draws, (None if raw["hits"] is None else set(raw["hits"]))


def delta(a, b, samples, rows):
    result = dict(left=a, right=b)
    for j, key in enumerate(("AP", "APeS")):
        x, y = samples[a][j], samples[b][j]
        ok = np.isfinite(x)
        require(
            np.array_equal(ok, np.isfinite(y)) and ok.sum() >= 950,
            "insufficient validation support",
        )
        result[key] = dict(
            delta=rows[a]["metrics"][key] - rows[b]["metrics"][key],
            ci95=np.percentile(x[ok] - y[ok], [2.5, 97.5]).tolist(),
            valid=int(ok.sum()),
        )
    return result


def validate(out, stage, clock):
    arms = val_arms(stage)
    if not arms:
        return None
    root = out / "val5017"
    root.mkdir(exist_ok=True)
    target = root / (str(len(arms)) + "-summary.json")
    if target.is_file():
        cached = read(target)
        require(
            cached["arms"] == list(arms) and cached["study"] == protocol(44)["study"],
            "unexpected validation cache",
        )
        for s in SEEDS:
            for arm in arms:
                row, _, _ = load_one(root / f"{s}-{arm}", key_for(out, s, arm)[1])
                require(
                    row == cached["results"][str(s)]["5"]["arms"][arm],
                    "stale validation entry",
                )
        return cached
    ds, gt = dataset(root, clock)
    bins = strata(gt, ds.rows)
    require(sum(len(v) for v in bins.values()) == 5266, "validation support changed")
    counts = weights(len(gt["images"]))
    tables = {}
    for s in SEEDS:
        rows, samples, hits = {}, {}, {}
        for arm in arms:
            dest = root / f"{s}-{arm}"
            evaluate_one(out, dest, s, arm, ds, gt, bins, counts, clock)
            rows[arm], samples[arm], hits[arm] = load_one(dest, key_for(out, s, arm)[1])
            release()
        pairs = [
            dict(delta(a, b, samples, rows), matched20=matched(hits[a], hits[b], bins))
            for a, b in DESIGN
            if a in arms and b in arms
        ]
        tables[str(s)] = {"5": dict(arms=rows, pairs=pairs)}
    summary = dict(
        study=protocol(44)["study"],
        arms=list(arms),
        results=tables,
        means=averages(tables),
        split="converted val5017, 56050 boxes, 5266 tiny, no ignore regions, A only; not official test",
    )
    write_json(target, summary)
    return summary
