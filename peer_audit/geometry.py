"""Read-only geometry diagnostic, no GPU, no use of model predictions.
Run from the structure30 checkout with its Python environment. Use
--val-dims FILE (cached JSON mapping names to [width,height]) or
--images Images.zip. With neither option only training and dev are evaluated.
Only aggregate counts are written to stdout. Accesses repository labels.zip.
"""

from pathlib import Path
import argparse
import hashlib
import json
from itertools import groupby
from collections import Counter
from zipfile import ZipFile


from soda_formal.data import Tiles, boxes_for, manifests, require
from structure30.data import order_rows, MICRO

ROOT = Path(__file__).resolve().parents[1] if __package__ else Path.cwd()
LABELS = ROOT / "labels.zip"
VAL_HASH = "c958ed96eb26fabf5251f14e71c34603b963caae1873b632aff4bf2204fee40e"


def audit(names, sizes, split, index=None):
    """IDs follow the original COCO annotations, including non-tiny rows."""
    require(names == sorted(set(names)), "unrecognized source order")
    counter = 0
    by_name = {n: i for i, n in enumerate(names)}
    tiles = order_rows(Tiles(None, None, sizes, names).rows, sizes)
    summary = Counter()
    per_class = [Counter() for _ in range(9)]
    summary.update(dict(images=len(names), tiles=len(tiles)))
    with ZipFile(LABELS) as z:
        for name, it in groupby(enumerate(tiles), key=lambda t: t[1][0]):
            width, height = sizes[name]
            rows = [
                (i // MICRO, x, y, min(x + 800, width), min(y + 800, height))
                for i, (_, x, y) in it
            ]
            boxes, classes = boxes_for(
                z.read(f"labels/{split}/{name}.txt"), width, height
            )
            for (left, t, r, b), label in zip(boxes.tolist(), classes.tolist()):
                counter += 1
                if (r - left) * (b - t) > 144:
                    continue
                v = []
                for i, (g, x, y, x2, y2) in enumerate(rows):
                    a, c, d, e = max(x, left), max(y, t), min(x2, r), min(y2, b)
                    if d <= a or e <= c:
                        continue
                    cx, cy = (a + d) / 2, (c + e) / 2
                    full = (a, c, d, e) == (left, t, r, b)
                    # Only consider peers sharing the microbatch and containing
                    # the center of the source crop's visible part of this GT.
                    room = min(cx - x, cy - y, x2 - cx, y2 - cy)

                    def margin_code(ax, ay, bx, by):
                        half_w, half_h = max(1, (r - left) / 2), max(1, (b - t) / 2)
                        return (
                            min(2, min(cx - ax, bx - cx) / half_w),
                            min(2, min(cy - ay, by - cy) / half_h),
                        )

                    source_code = margin_code(x, y, x2, y2)
                    others = []
                    for j, (h, u, w, u2, w2) in enumerate(rows):
                        if i == j or h != g or not (u <= cx < u2 and w <= cy < w2):
                            continue
                        ok = u <= left and w <= t and r <= u2 and b <= w2
                        diff = min(cx - u, cy - w, u2 - cx, w2 - cy) - room
                        others.append(
                            (ok, diff, source_code != margin_code(u, w, u2, w2))
                        )
                    v.append((full, room, others))
                require(v, "GT falls outside image")
                hit = dict(
                    tiny=1,
                    views=len(v),
                    cut_views=sum(not f for f, _, _ in v),
                    ever_full=any(f for f, _, _ in v),
                    ever_cut=any(not f for f, _, _ in v),
                    more_than_one_view=len(v) > 1,
                    any_peer=any(o for _, _, o in v),
                    cut_with_full_peer=any(
                        not f and any(k for k, _, _ in o) for f, _, o in v
                    ),
                    full_view_with_full_peer=any(
                        f and any(k for k, _, _ in o) for f, _, o in v
                    ),
                    never_cut_with_peer=all(f for f, _, _ in v)
                    and any(o for _, _, o in v),
                )
                for margin in (16, 32, 64):
                    # Different full views may offer more room around the same center.
                    hit[f"both_full_gain_{margin}"] = any(
                        f and any(ok and gain >= margin for ok, gain, _ in o)
                        for f, _, o in v
                    )
                    hit[f"near_edge_both_full_{margin}"] = any(
                        f
                        and room <= margin
                        and any(ok and gain >= margin for ok, gain, _ in o)
                        for f, room, o in v
                    )
                    hit[f"gain_distinguishable_{margin}"] = any(
                        f
                        and any(ok and gain >= margin and code for ok, gain, code in o)
                        for f, _, o in v
                    )
                if hit["cut_with_full_peer"]:
                    group = "repair"
                elif hit["both_full_gain_32"]:
                    group = "context"
                elif hit["any_peer"]:
                    group = "other_peer"
                else:
                    group = "no_peer"
                hit["group_" + group] = True
                hit["overlap_cut_context"] = (
                    hit["cut_with_full_peer"] and hit["both_full_gain_32"]
                )
                hit["context_coded"] = (
                    group == "context" and hit["gain_distinguishable_32"]
                )
                if index is not None:
                    require(counter not in index, "repeated annotation")
                    index[counter] = (
                        by_name[name],
                        group,
                        int(label),
                        hit["both_full_gain_16"],
                        hit["both_full_gain_64"],
                    )
                summary.update(hit)
                per_class[label].update(hit)
    return dict(total=dict(summary), per_class=[dict(c) for c in per_class])


def main():
    p = argparse.ArgumentParser()
    opt = p.add_mutually_exclusive_group()
    opt.add_argument("--val-dims", type=Path)
    opt.add_argument("--images", type=Path)
    args = p.parse_args()
    sizes, names = manifests(LABELS)
    result = {key: audit(names[key], sizes, "train") for key in ("screen30", "fastdev")}
    if args.images or args.val_dims:
        with ZipFile(LABELS) as z:
            ids = sorted(
                Path(x).stem
                for x in z.namelist()
                if x.startswith("labels/val/") and x.endswith(".txt")
            )
        if args.val_dims:
            v = json.loads(args.val_dims.read_text(encoding="utf8"))
        else:
            from PIL import Image

            v = {}
            with ZipFile(args.images) as z:
                for n in ids:
                    with z.open(n + ".jpg") as fp, Image.open(fp) as im:
                        v[n] = list(im.size)
        require(set(ids).isdisjoint(sizes) and sorted(v) == ids, "validation layout")
        require(
            hashlib.sha256(
                json.dumps(v, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            == VAL_HASH,
            "unexpected validation dimensions",
        )
        result["val5017"] = audit(ids, v, "val")
    for k, (tiny, peer) in {
        "screen30": (3340, None),
        "fastdev": (510, 287),
        "val5017": (5266, 2686),
    }.items():
        if k in result:
            row = result[k]["total"]
            require(row["tiny"] == tiny, "tiny support changed")
            if peer is not None:
                require(row["any_peer"] == peer, "peer support changed")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
