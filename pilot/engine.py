"""Single-GPU training. Both probe and formal runs execute the identical update."""
import time

import torch
from torch.nn.utils import clip_grad_norm_

from aligned30.models import training
from soda_formal.base import criterion
from soda_formal.data import require
from soda_formal.train import make_loader
from .data import matches, extents
from .evaluate import infer
from .model import Pilot


def build(arm, weights, seed, device):
    torch.manual_seed(seed)
    model = Pilot(arm, weights).to(device)
    training(model)
    groups = [list(model.backbone.parameters()),
              [p for n, p in model.named_parameters() if not n.startswith('backbone.')]]
    opt = torch.optim.AdamW([dict(params=p, lr=lr) for p, lr in zip(groups, (2e-5, 2e-4))],
                            weight_decay=.000065, fused=device == 'cuda')
    torch.manual_seed(seed)
    return model, criterion().to(device), opt


def update(state, batch, sizes, micro, step, device='cuda', effective=16):
    model, fn, opt = state
    x, flags, ts, meta = batch
    require(len(x) == effective and micro in (2, 4, 8, 16) and effective % micro == 0, 'microbatch')
    opt.zero_grad(set_to_none=True)
    for g, lr in zip(opt.param_groups, (2e-5, 2e-4)):
        g['lr'] = lr*min(1., (step+1)/500)
    totals, num_links, queries = {}, 0, 0
    for i in range(0, effective, micro):
        part = slice(i, i+micro)
        z = x[part].to(device).float()/255
        links = matches(ts[part])
        num_links += len(links)
        t = [{k: v.to(device) for k, v in row.items()} for row in ts[part]]
        valid = extents(meta[part], sizes, device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
            pred, aux, _ = model(z, flags[part].to(device), t, links, valid)
            queries += pred['pred_logits'].shape[1]*micro
            parts = dict(detect=sum(fn(pred, t).values()), **aux)
            loss = sum(parts.values())*(micro/effective)
        loss.backward()
        for k, v in parts.items():
            totals[k] = totals.get(k, 0.) + v.detach()*(micro/effective)
        del pred, parts, loss, aux
    norm = clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    vals = torch.stack([*totals.values(), norm])
    require(torch.isfinite(vals).all().item(), 'non-finite update')
    opt.step()
    return dict(zip([*totals, 'grad_norm'], vals.tolist()), links=num_links, mean_queries=queries/effective)


def probe(state, train, val, order, workers, micro, steps):
    model = state[0]
    torch.cuda.reset_peak_memory_stats()
    positives, max_query = 0, 0
    for k, batch in enumerate(make_loader(train, order[:16*(steps+3)], workers, 16)):
        if k == 3:
            torch.cuda.synchronize()
            start = time.perf_counter()
        positives += sum(len(t['labels']) for t in batch[2])
        record = update(state, batch, train.sizes, micro, k)
        max_query = max(max_query, record['mean_queries'])
    torch.cuda.synchronize()
    train_s = (time.perf_counter()-start)/steps
    require(positives > 0 and k == steps+2, 'invalid probe')
    model.eval()
    n = 16*steps
    for k, batch in enumerate(make_loader(val, range(n+2*micro), workers, micro)):
        if k == 2:
            torch.cuda.synchronize()
            start = time.perf_counter()
        infer(model, batch, val.sizes)
    torch.cuda.synchronize()
    infer_s = (time.perf_counter()-start)/n
    allocated = torch.cuda.max_memory_allocated()/2**30
    reserved = torch.cuda.max_memory_reserved()/2**30
    total = torch.cuda.get_device_properties(0).total_memory/2**30
    # Does not include NMS/COCO/checkpoints. Allow time for those in the plan.
    minutes = (train_s*(len(order)//16) + infer_s*len(val))/60
    return dict(measured_steps=steps, warmup=3, positive_rows=positives,
                max_batch_mean_queries=max_query, seconds_per_update=train_s, seconds_per_tile=infer_s,
                raw_epoch_minutes=minutes, planning_minutes=[minutes*1.15+3, minutes*1.35+8],
                allocated_GiB=allocated, reserved_GiB=reserved, gpu_GiB=total,
                headroom_ok=reserved < total*.80 and allocated < total*.75)
