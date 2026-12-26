"""Scale fields, object-relative sampling and cross-view supervision."""
import torch
from torch import nn
import torch.nn.functional as F


def up(z, ref):
    return F.interpolate(z, size=ref.shape[-2:], mode='bilinear', align_corners=False)


def project(c, k):
    return nn.Sequential(nn.Conv2d(c, k, 1, bias=False), nn.GroupNorm(4, k), nn.SiLU())


def zero(m):
    nn.init.zeros_(m.weight)
    if m.bias is not None:
        nn.init.zeros_(m.bias)
    return m


class ScaleField(nn.Module):
    """Full log-width/height at visible centers and three regional size histograms."""
    def __init__(self):
        super().__init__()
        self.fine = project(256, 16)
        self.medium = project(256, 16)
        self.head = nn.Sequential(project(32, 16), nn.Conv2d(16, 4, 1))
        nn.init.constant_(self.head[-1].bias[0], -4.)
        self.region = nn.Sequential(nn.Conv2d(512, 32, 1), nn.SiLU(), nn.Conv2d(32, 6, 1))
        self.register_buffer('centers', torch.arange(-1., 4.))

    def forward(self, feats):
        a, b, c, d = feats
        z = self.fine(a)
        raw = self.head(torch.cat((z, up(self.medium(b), z)), 1)).float()
        obj, local, u = raw.split([1, 2, 1], 1)
        u = F.softplus(u)
        priors, outputs = [], []
        for n in (1, 2, 4):
            cat = torch.cat([F.adaptive_avg_pool2d(f, n) for f in (c, d)], 1)
            reg = self.region(cat).float()
            logits, aspect = reg.split([5, 1], 1)
            mu = (logits.softmax(1) * self.centers[None, :, None, None]).sum(1, keepdim=True)
            priors.append(up(torch.cat([mu+aspect, mu-aspect], 1), local))
            outputs.append(reg)
        prior = sum(priors)/3
        fused = torch.lerp(prior, local, (-u).exp())
        return dict(z=z, obj=obj, local=local, u=u, regional=outputs, fused=fused)


def widths(logwh):
    # Bound sampling radii only. Neither regression targets nor decoded boxes are clamped here.
    return (12 * torch.exp2(logwh.detach().float())).clamp(4, 96)


def center_samples(field, i, xy):
    h, w = field.shape[-2:]
    x, y = (xy * xy.new_tensor([w, h])).long().unbind(-1)
    return field.permute(0, 2, 3, 1)[i, y.clamp(0, h-1), x.clamp(0, w-1)].float()


def balanced(logits, y, valid):
    loss = F.binary_cross_entropy_with_logits(logits, y.clamp_min(0), reduction='none')
    mask = torch.stack([(y == k) & valid for k in (0, 1)])
    count = mask.sum(1)
    return ((loss * mask).sum(1) / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)


def supervise(f, ts, pairs, tile):
    obj = f['obj']
    n, _, h, w = obj.shape
    def cat(key):
        return torch.cat([t[key] for t in ts])
    i = torch.cat([torch.full_like(t['labels'], k) for k, t in enumerate(ts)])
    xy, size = cat('boxes').float().split(2, -1)
    wh = cat('full_wh').float()
    truth = (wh / 12).log2()
    x, y = (xy * xy.new_tensor([w, h])).long().unbind(-1)
    ix = (i*h+y.clamp(0, h-1))*w+x.clamp(0, w-1)
    count = obj.new_zeros(n*h*w).scatter_add_(0, ix, torch.ones_like(ix, dtype=obj.dtype))
    ok = count[ix] == 1
    frac = ((size*tile).prod(1)/wh.prod(1)).clamp(0, 1)
    weight = ok * frac
    # Focal center supervision, ignore collisions. Average over positive centers.
    target = (count == 1).float()
    p = obj.flatten()
    focal = F.binary_cross_entropy_with_logits(p, target, reduction='none') * (target-p.sigmoid()).square()
    loss = {'center': .04 * (focal * (count < 2)).sum() / target.sum().clamp_min(n)}
    def sample(z):
        return center_samples(z, i, xy)
    logwh = sample(f['local'])
    u = sample(f['u']).flatten()
    residual = (logwh-truth).abs().mean(1)
    loss['local'] = .1 * ((residual * (-u).exp() + u)*weight).sum() / weight.sum().clamp_min(1)
    bins = truth.mean(1, keepdim=True).clamp(-1, 3)
    hist = (1-(bins - torch.arange(-1., 4., device=p.device)).abs()).relu()
    aspect = (truth[:, 0]-truth[:, 1])*.5
    reg = 0
    for z in f['regional']:
        v = sample(z)
        err = -(hist*v[:, :5].log_softmax(-1)).sum(-1) + F.smooth_l1_loss(v[:, 5], aspect, reduction='none')
        reg = reg + (err*weight).sum()/weight.sum().clamp_min(1)
    loss['region'] = .05*reg/len(f['regional'])
    if 'visibility' in f:
        loss['visibility'] = .05*balanced(sample(f['visibility']), cat('visible'), ok[:, None])
    if 'align' in f:
        ids = torch.as_tensor(pairs, device=p.device, dtype=torch.long).reshape(-1, 2)
        a, b = ids.unbind(-1)
        better = frac[a] >= frac[b]
        t, s = torch.where(better, a, b), torch.where(better, b, a)
        link = weight[s] * ok[t] * (frac[t] >= .75)
        embed = F.normalize(sample(f['align']), dim=-1)
        scale = sample(f['fused'])
        error = (scale[s]-scale[t].detach()).abs().mean(1) + 1-(embed[s]*embed[t].detach()).sum(1)
        loss['consistency'] = .05 * (error * link).sum()/link.sum().clamp_min(1)
    return loss


class Edge(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(project(24, 16), nn.Conv2d(16, 4, 1))

    def forward(self, z, internal):
        _, _, h, w = z.shape
        y, x = torch.meshgrid((torch.arange(h, device=z.device)+.5)/h,
                              (torch.arange(w, device=z.device)+.5)/w, indexing='ij')
        flag = internal[:, :, None, None].expand(-1, -1, h, w)
        dist = torch.where(flag, torch.stack((x, 1-x, y, 1-y)), 1.)
        return self.net(torch.cat((z, flag.to(z.dtype), dist.to(z.dtype)), 1))


def sample_at(z, xy):
    return F.grid_sample(z.float(), xy.float()*2-1, align_corners=False)


class Interaction(nn.Module):
    """Eight samples of the P2 map per P3 site, with separate inner/outer support."""
    def __init__(self, kind, feedback=False):
        super().__init__()
        self.kind = kind
        self.gate = nn.Conv2d(256, 1, 1)
        self.out = zero(nn.Conv2d(16, 256, 1, bias=False))
        if feedback:
            self.reverse = nn.ModuleList([zero(nn.Conv2d(16, 256, 1, bias=False)) for _ in range(2)])
        self.register_buffer('axes', torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]]))

    def forward(self, feats, f, tile):
        a, b, c, d = feats
        batch, _, h, w = b.shape
        z, prob = f['z'], f['obj'].detach().sigmoid()
        wh = up(widths(f['local' if self.kind == 'local' else 'fused']), b)
        if self.kind in ('fixed', 'fixed_blind'):
            wh = torch.full_like(wh, 12.)
        yy, xx = torch.meshgrid((torch.arange(h, device=b.device)+.5)/h,
                                (torch.arange(w, device=b.device)+.5)/w, indexing='ij')
        center = torch.stack([xx, yy], -1)[None, :, :, None, :]
        offset = wh.permute(0, 2, 3, 1).unsqueeze(3)*self.axes/tile
        def ring(radius, outer):
            grid = (center + offset*radius).reshape(batch, h, w*4, 2)
            margin = .5/z.shape[-1]
            valid = ((grid >= margin) & (grid <= f['extent']-margin)).all(-1)[:, None].float()
            if outer:
                valid = valid*(1-sample_at(prob, grid))
            values = sample_at(z, grid)
            total = valid.reshape(batch, 1, h, w, 4).sum(-1)
            mean = (values*valid).reshape(batch, -1, h, w, 4).sum(-1)/total.clamp_min(1e-5)
            return mean, total > .05
        inside, ok1 = ring(.25, False)
        outside, ok2 = ring(.75, True)
        gate = torch.sigmoid(up(self.gate(d), b).float())
        if self.kind in ('blind', 'fixed_blind'):
            gate = torch.full_like(gate, .5)
        focus = F.max_pool2d(prob, 2)
        signal = (inside-outside) * ok1 * ok2 * gate * (.25+.75*focus)
        feats[0] = a + .5*self.out(up(signal, a))
        if hasattr(self, 'reverse'):
            for k, layer in enumerate(self.reverse, 1):
                feat = feats[k]
                pooled = F.adaptive_avg_pool2d(signal*focus, feat.shape[-2:])
                mass = F.adaptive_avg_pool2d(focus, feat.shape[-2:])
                feats[k] = feat + .25*layer(pooled/(mass+.05))
        return feats
