"""Attach new paths to the existing four-level BUTR without changing legacy models."""
from functools import partial

import torch
from torch import nn
from aligned30.models import detr
from soda_formal.routing import DetailRouter
from .scale import ScaleField, Interaction, Edge, project, zero, sample_at, widths, supervise

ARMS = ('BUTR', 'Guide', 'Scale', 'Fixed', 'FixedBlind', 'Local', 'Blind', 'Adapt', 'Back',
        'Qsame', 'Qsplit', 'Edge', 'Views', 'Joint')
SBI = {'Fixed': 'fixed', 'FixedBlind': 'fixed_blind', 'Local': 'local', 'Blind': 'blind', 'Adapt': 'adaptive',
       'Back': 'adaptive', 'Joint': 'adaptive'}


class QueryReadout(nn.Module):
    """Keep one set of selected reference points. Read different support for two heads."""
    def __init__(self, dec, split):
        super().__init__()
        self.split = split
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(256, 64), nn.SiLU(),
                                                   zero(nn.Linear(64, 256))) for _ in range(2)])
        self.register_buffer('pattern', torch.tensor(
            [[0., 0.], [-.5, 0.], [.5, 0.], [0., -.5], [0., .5]]))
        # Install once. Context is scoped to a single decoder call (no DDP/reentrancy).
        dec.decoder.register_forward_pre_hook(self.read)
        for j, group in enumerate((dec.dec_score_head, dec.dec_bbox_head)):
            for head in group:
                head.register_forward_pre_hook(partial(self.inject, j))
        self.clear()

    def clear(self):
        self.inputs = self.delta = None

    def read(self, module, args):
        feats, scale, tile, extent = self.inputs
        xy = args[1].detach().float().sigmoid()[..., :2].unsqueeze(2)
        wh = sample_at(widths(scale), xy).permute(0, 2, 3, 1) / tile
        self.delta = []
        for j, head in enumerate(self.heads):
            levels = (1, 2, 3) if j == 0 else (0, 1)
            factor = (2., .75)[j] if self.split else 1.
            grid = xy + factor*wh*self.pattern
            valid = ((grid >= 0) & (grid <= extent)).all(-1)[:, None]
            pooled = sum(sample_at(feats[k], grid) for k in levels)/len(levels)
            value = (pooled*valid).sum(-1)/valid.sum(-1).clamp_min(1)
            self.delta.append(.25*head(value.transpose(1, 2)))

    def inject(self, j, module, args):
        return (args[0] + self.delta[j].to(args[0].dtype), *args[1:])


class Pilot(nn.Module):
    def __init__(self, arm, weights=None):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        base = detr('BUTR', weights)
        self.backbone, self.encoder, self.decoder = base.backbone, base.encoder, base.decoder
        self.router = DetailRouter('G0' if arm == 'BUTR' else 'G1')
        if arm not in ('BUTR', 'Guide'):
            self.field = ScaleField()
        if arm in SBI:
            self.interact = Interaction(SBI[arm], arm in ('Back', 'Joint'))
        if arm in ('Qsame', 'Qsplit', 'Joint'):
            self.query = QueryReadout(self.decoder, arm != 'Qsame')
        if arm in ('Edge', 'Views', 'Joint'):
            self.edge = Edge()
        if arm in ('Views', 'Joint'):
            self.align = project(16, 8)

    def forward(self, x, internal, targets=None, pairs=(), valid=None):
        tile = x.shape[-1]
        if tile != x.shape[-2] or tile % 32:
            raise ValueError('expected square tile divisible by 32')
        enc = self.encoder(self.backbone(x), targets, tile, tile)
        feats, _ = self.router(enc['feats'])
        losses, visibility = {}, None
        if hasattr(self, 'field'):
            f = self.field(feats)
            f['extent'] = (valid[:, None, None, :] if valid is not None else 1.)
            if hasattr(self, 'edge'):
                visibility = f['visibility'] = self.edge(f['z'], internal)
            if self.training:
                if hasattr(self, 'align'):
                    f['align'] = self.align(f['z'])
                losses = supervise(f, targets, pairs, tile)
            if not self.training:
                losses = {key: f[key] for key in ('local', 'fused', 'u')}
            if hasattr(self, 'interact'):
                feats = self.interact(feats, f, tile)
            if hasattr(self, 'query'):
                self.query.inputs = (feats, f['fused'], tile, f['extent'])
        enc['feats'] = feats
        try:
            pred = self.decoder(enc, targets, None)
        finally:
            if hasattr(self, 'query'):
                self.query.clear()
        return pred, losses, visibility
