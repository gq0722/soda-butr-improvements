"""Post-prediction diagnostics. Labels enter this code only after the network returns."""
import torch

from soda_formal.data import require


class Audit:
    def __init__(self):
        self.grid = []
        self.samples = []

    def add(self, maps, targets):
        xy = maps['xy']
        n, _, h, w = xy.shape
        device = xy.device
        # Mean of the regional coefficients of the cells actually read. For
        # legacy this is a coefficient diagnostic, not a linearized pixel width.
        valid = (xy.permute(0, 2, 3, 1) <= maps['extent']).all(-1)
        coeff = maps['weight3'][:, 0]
        self.grid.append(torch.stack([valid.sum(), (valid*coeff).sum(),
                                      ((coeff > .05) & valid).sum(),
                                      (valid & ~maps['unique'][:, 0]).sum(), *maps['power'].unbind()]))
        ids = torch.cat([torch.full_like(t['labels'], i) for i, t in enumerate(targets)]).to(device)
        if not len(ids):
            return

        def cat(k):
            return torch.cat([t[k] for t in targets]).to(device)
        center, size = cat('boxes').split(2, dim=1)
        full = cat('full_wh')
        truth = (full/12).log2()
        gt_cell = (center*center.new_tensor([2*w, 2*h])).long()
        x, y = gt_cell[:, 0].clamp(0, 2*w-1), gt_cell[:, 1].clamp(0, 2*h-1)
        px, py = x//2, y//2
        _, ix, counts = torch.unique((ids*h+py)*w+px, return_inverse=True, return_counts=True)
        crowded = counts[ix] > 1

        def at(key, fine=False):
            j, k = (y, x) if fine else (py, px)
            return maps[key].permute(0, 2, 3, 1)[ids, j, k]

        local, prior = at('local', True), at('prior', True)
        lo, hi = torch.minimum(local, prior), torch.maximum(local, prior)
        # Best per-axis convex combination is a diagnostic lower bound on MAE.
        # This tensor never enters detection or the reported AP.
        oracle = torch.minimum(hi, torch.maximum(lo, truth))
        def err(t):
            return (t-truth).abs().mean(1)
        miss = ((at('xy')-center).abs()*800 > size*400+1e-4).any(1)
        hit = at('unique')[:, 0] & (at('index')[:, 0] == y*2*w+x)
        cut = ((size*800).round().prod(1) < full.prod(1))
        tiny = full.prod(1) <= 144
        vals = [cat('labels'), tiny, cut, crowded, hit, miss,
                err((at('wh')/12).log2()), err(local), err(prior), err(at('fused', True)),
                err(oracle), err(prior) < err(local), at('weight2', True)[:, 0], at('weight3')[:, 0]]
        self.samples.append(torch.stack([v.float() for v in vals], 1).cpu())

    def finish(self):
        require(self.grid and self.samples, 'missing diagnostic data')
        count, weight, strong, tie, power, residual = torch.stack(self.grid).double().sum(0).tolist()
        x = torch.cat(self.samples).double()
        require(torch.isfinite(x).all().item() and count > 0, 'invalid diagnostic data')
        tiny, cut, crowd = x[:, 1:4].bool().T
        masks = dict(all=tiny | ~tiny, tiny=tiny, tiny_intact=tiny & ~cut,
                     tiny_cut=tiny & cut, crowded=crowd, tiny_crowded=tiny & crowd,
                     people=x[:, 0] == 0, rider=x[:, 0] == 1, bicycle=x[:, 0] == 2)
        keys = ['peak_cell_hit', 'sample_outside', 'read_mae_log2', 'local_mae_log2',
                'prior_mae_log2', 'native_fused_mae_log2', 'oracle_lower_mae_log2',
                'prior_win_rate', 'native_weight_at_label', 'weight_at_parent']
        result = {}
        for name, mask in masks.items():
            v = x[mask, 4:]
            result[name] = dict(views=len(v))
            if len(v):
                result[name].update(zip(keys, v.mean(0).tolist()))
        return dict(p3_sites=int(count), regional_weight=weight/count,
                    p2_residual_norm_ratio=(residual/max(power, 1e-30))**.5,
                    weight_above_005=strong/count, tied_or_zero=tie/count, groups=result)
