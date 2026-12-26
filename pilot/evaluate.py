"""One forward per tile. Score the original-image NMS and fusion rules separately."""
import itertools
import json
import torch

from aligned30.paired import ground_truth
from cross_tile_geometry import apply_group_and_nms, cross_tile_edges, geometry_controls, prepare_pairs
from soda_formal.evaluate import metrics
from soda_formal.train import make_loader
from soda_formal.data import require
from .data import extents
from .scale import center_samples


def fuse(groups, coords, w, h, learned):
    rows = torch.cat(groups)
    pairs = prepare_pairs(groups, coords)
    geom = geometry_controls(rows, pairs, w, h)
    names = ['A', 'S']
    if learned:
        names.append('L')
        numer = torch.zeros_like(geom['S'])
        denom = torch.zeros_like(numer)
        for j, (box, dist, internal) in enumerate(cross_tile_edges(rows, pairs, w, h)):
            # Predictions are L,R,T,B. Geometry is x1,y1,x2,y2.
            quality = rows[pairs[:, j], 6:10][:, [0, 2, 1, 3]]
            weight = torch.where(internal, quality, 1.) * rows[pairs[:, j], 4:5]
            numer += box*weight
            denom += weight
        candidate = numer/denom.clamp_min(1e-6)
        ok = (candidate[:, 2:] > candidate[:, :2]).all(1) & (denom > 1e-6).all(1)
        geom['L'] = torch.where(ok[:, None], candidate, geom['S'])
    return {g: apply_group_and_nms(rows[:, :6], pairs, g, geom, w, h) for g in names}, len(pairs)


@torch.no_grad()
def infer(model, batch, sizes, device='cuda', diag=None):
    x, flags, targets, meta = batch
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
        p, fields, edge = model(x.to(device).float()/255, flags.to(device),
                                valid=extents(meta, sizes, device))
    scores, cls = p['pred_logits'].float().sigmoid().max(-1)
    b = p['pred_boxes'].float()
    xy, radius = b[:, :, :2]*800, b[:, :, 2:]*400
    box = torch.cat([xy-radius, xy+radius], -1).clamp_(0, 800)
    columns = [box, scores[..., None], cls[..., None].float()]
    if edge is not None:
        q = torch.arange(len(x), device=device).repeat_interleave(b.shape[1])
        prob = center_samples(edge, q, b[:, :, :2].reshape(-1, 2)).sigmoid()
        columns.append(prob.view(len(x), -1, 4))
    rows = torch.cat(columns, -1).cpu()
    require(torch.isfinite(rows).all(), 'nonfinite prediction')
    if fields and diag is not None:
        # GT is accessed only AFTER prediction, to measure width/height error.
        idx = torch.cat([torch.full_like(t['labels'], k) for k, t in enumerate(targets)]).to(device)
        xy = torch.cat([t['boxes'][:, :2] for t in targets]).to(device)
        truth = (torch.cat([t['full_wh'] for t in targets]).to(device)/12).log2()
        values = [(center_samples(fields[key], idx, xy)-truth).abs().mean(1)
                  for key in ('local', 'fused')]
        values.append(center_samples(fields['u'], idx, xy).flatten())
        diag.append(torch.stack(values, 1).cpu())
    return rows


def evaluate(model, ds, micro, workers, dest, device='cuda'):
    model.eval()
    gt = ground_truth()
    diag = []
    results = {'A': [], 'S': []}
    if hasattr(model, 'edge'):
        results['L'] = []
    count, n_pairs = 0, 0
    def stream():
        for batch in make_loader(ds, range(len(ds)), workers, micro):
            raw = infer(model, batch, ds.sizes, device, diag)
            for (n, x, y), rows in zip(batch[-1], raw):
                w, h = ds.sizes[n]
                rows[:, :4] += rows.new_tensor([x, y, x, y])
                rows[:, :4:2].clamp_(0, w)
                rows[:, 1:4:2].clamp_(0, h)
                ok = (rows[:, 4] >= .02) & (rows[:, 2:4] > rows[:, :2]).all(1)
                yield n, (x, y), rows[ok]
    for n, parts in itertools.groupby(stream(), lambda v: v[0]):
        require(n == ds.names[count], 'evaluation order')
        count += 1
        _, coords, groups = zip(*parts)
        sets, pairs = fuse(groups, coords, *ds.sizes[n], 'L' in results)
        n_pairs += pairs
        for g, rows in sets.items():
            results[g].extend(dict(r, image_id=int(n)) for r in rows)
    require(count == len(ds.names) == len(gt['images']), 'incomplete validation')
    out = dict(images=count, tiles=len(ds), pairs=n_pairs, metrics={})
    if diag:
        a = torch.cat(diag)
        out['scale_per_visible_instance'] = dict(zip(('local_mae_log2', 'fused_mae_log2', 'uncertainty'),
                                                      a.mean(0).tolist()))
    for g, det in results.items():
        # COCO.loadRes mutates the list, so persist raw detections first.
        (dest/f'predictions_{g}.json').write_text(json.dumps(det, separators=(',', ':'), allow_nan=False))
        out['metrics'][g] = metrics(gt, det)
    return out
