"""Evaluation-only changes to where Adapt reads sizes and samples P2."""
import torch
from torch import nn
from torch.nn import functional as F

from pilot.scale import up, widths, sample_at

MODES = ('legacy', 'size', 'anchor', 'fixed12', 'local', 'mix10')


def regional(f):
    """Reconstruct the original P4/P5 prior from the three exported logits."""
    bins = torch.arange(-1., 4., device=f['local'].device)[None, :, None, None]
    priors = []
    for reg in f['regional']:
        mu = (reg[:, :5].softmax(1)*bins).sum(1, keepdim=True)
        a = reg[:, 5:]
        priors.append(up(torch.cat((mu+a, mu-a), 1), f['local']))
    return sum(priors)/len(priors)


def choose(f, mode):
    if mode not in MODES:
        raise ValueError(mode)
    prob = f['obj'].sigmoid()
    n, _, h2, w2 = prob.shape
    if h2 % 2 or w2 % 2:
        raise ValueError('expected an even P2 lattice')
    h, w = h2//2, w2//2
    confidence, index = F.max_pool2d(prob, 2, return_indices=True)
    maxima = prob == confidence.repeat_interleave(2, 2).repeat_interleave(2, 3)
    unique = (F.avg_pool2d(maxima.float(), 2) == .25) & (confidence > 0)
    prior = regional(f)
    scale = f['fused']
    if mode == 'local':
        scale = f['local']
    if mode == 'mix10':
        scale = torch.lerp(f['local'], prior, .10)
    wh = widths(scale)
    average = F.interpolate(wh, size=(h, w), mode='bilinear', align_corners=False)
    yy, xx = torch.meshgrid((torch.arange(h, device=prob.device)+.5)/h,
                            (torch.arange(w, device=prob.device)+.5)/w, indexing='ij')
    xy = torch.stack([xx, yy], 0).expand(n, -1, -1, -1)
    def pick(field):
        ix = index.flatten(2).expand(-1, field.shape[1], -1)
        return field.flatten(2).gather(2, ix).reshape(n, field.shape[1], h, w)
    wh3 = average
    weight2 = 1 - (-f['u']).exp()
    weight3 = F.avg_pool2d(weight2, 2)
    if mode in ('size', 'anchor'):
        wh3 = torch.where(unique, pick(wh), average)
        weight3 = torch.where(unique, pick(weight2), weight3)
    if mode == 'anchor':
        center = torch.cat((((index % w2)+.5)/w2, ((index // w2)+.5)/h2), 1)
        xy = torch.where(unique, center, xy)
    if mode == 'fixed12':
        wh3 = torch.full_like(average, 12.)
    if mode in ('fixed12', 'local', 'mix10'):
        weight3 = torch.full_like(weight3, .1 if mode == 'mix10' else 0.)
    return dict(xy=xy, wh=wh3, unique=unique, index=index, prior=prior, prob=prob,
                weight2=weight2, weight3=weight3, focus=confidence)


def interact(block, feats, f, pick, tile):
    # The two rings, padding mask, suppression, gates and residual are frozen
    # to pilot.scale.Interaction at 1eb7253. Only xy and wh are substituted.
    a, b, _, d = feats
    n, _, h, w = b.shape
    z = f['z']
    center = pick['xy'].permute(0, 2, 3, 1).unsqueeze(3)
    offset = pick['wh'].permute(0, 2, 3, 1).unsqueeze(3)*block.axes/tile

    def ring(radius, outer):
        grid = (center + offset*radius).reshape(n, h, w*4, 2)
        margin = .5/z.shape[-1]
        valid = ((grid >= margin) & (grid <= f['extent']-margin)).all(-1)[:, None].float()
        if outer:
            valid = valid*(1-sample_at(pick['prob'], grid))
        values = sample_at(z, grid)
        total = valid.reshape(n, 1, h, w, 4).sum(-1)
        mean = (values*valid).reshape(n, -1, h, w, 4).sum(-1)/total.clamp_min(1e-5)
        return mean, total > .05

    inside, ok1 = ring(.25, False)
    outside, ok2 = ring(.75, True)
    gate = torch.sigmoid(up(block.gate(d), b).float())
    signal = (inside-outside)*ok1*ok2*gate*(.25+.75*pick['focus'])
    return [a+.5*block.out(up(signal, a)), *feats[1:]]


class FrozenReadout(nn.Module):
    def __init__(self, original):
        super().__init__()
        if original.kind != 'adaptive' or hasattr(original, 'reverse'):
            raise ValueError('expected e5 Adapt interaction')
        self.original = original
        self.mode = 'legacy'
        self.maps = None

    def forward(self, feats, f, tile):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError('frozen evaluation only')
        sel = choose(f, self.mode)
        self.maps = {**sel, 'local': f['local'], 'fused': f['fused'], 'extent': f['extent']}
        before = feats[0]
        if self.mode == 'legacy':
            output = self.original(feats, f, tile)
        else:
            output = interact(self.original, feats, f, sel, tile)
        # Telemetry after the residual. No updates to features or parameters.
        norm = torch.linalg.vector_norm
        self.maps['power'] = torch.stack([norm(t, dtype=torch.float32).square()
                                         for t in (before, output[0]-before)])
        return output
