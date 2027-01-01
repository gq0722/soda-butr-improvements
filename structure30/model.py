"""Three interventions on one unchanged BUTR-S proposal/decoder budget.

A: foreground and size-conditioned writeback into P2/P3.
B: separate region and signed border evidence at EACH decoder layer.
C: query-conditioned same-image exchange across real overlapping tiles.
No module consumes labels at inference. The training targets for A are used
only in the auxiliary objective, after detector predictions have been made.
"""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from aligned30.models import detr
from soda_formal.data import require

ARMS = ("R", "A", "B", "C", "AB", "AC", "BC", "ABC", "Aux")


def zero(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def project(channels, width=16):
    return nn.Sequential(
        nn.Conv2d(channels, width, 1, bias=False), nn.GroupNorm(4, width), nn.SiLU()
    )


def sample(x, grid):
    # Keep subpixel coordinates and interpolation in float32 under BF16.
    return F.grid_sample(x.float(), grid.float() * 2 - 1, align_corners=False)


class ScaleWrite(nn.Module):
    """A. Continuous interpolation among three spatial receptive fields."""

    def __init__(self):
        super().__init__()
        self.raw = project(64)
        self.fine = project(256)
        self.coarse = project(256)
        self.joint = nn.Sequential(
            nn.Conv2d(48, 24, 1, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1, groups=24, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
        )
        self.field = nn.Conv2d(24, 11, 1)  # center, log size and 9 categories
        nn.init.constant_(self.field.bias[0], -5.0)
        self.experts = nn.ModuleList(
            nn.Conv2d(24, 24, 3, padding=r, dilation=r, groups=24, bias=False)
            for r in (1, 2, 4)
        )
        self.channels = nn.Conv2d(9, 24, 1, bias=False)
        self.mix = project(24, 24)
        self.p2 = zero(nn.Conv2d(24, 256, 1, bias=False))
        self.p3 = zero(nn.Conv2d(24, 256, 1, bias=False))
        self.register_buffer("bins", torch.tensor([-1.0, 0.5, 2.0]).view(1, 3, 1, 1))

    def forward(self, c2, feats, write=True, intervention=None):
        p2, p3, *tail = feats
        shallow = self.raw(c2)
        detail = shallow - F.avg_pool2d(shallow, 3, 1, 1, count_include_pad=False)
        context = F.interpolate(
            self.coarse(p3), size=p2.shape[-2:], mode="bilinear", align_corners=False
        )
        latent = self.joint(torch.cat([detail, self.fine(p2), context], 1))
        raw = self.field(latent).float()
        if not write:
            return feats, raw
        location, extent, cls = raw.split((1, 1, 9), 1)
        if intervention == "flat":
            extent = torch.zeros_like(extent)
        if intervention == "uniform":
            cls = torch.zeros_like(cls)
        weights = (-0.8 * (extent - self.bins).square()).softmax(1).to(latent.dtype)
        z = sum(op(latent) * weights[:, i : i + 1] for i, op in enumerate(self.experts))
        value = self.mix(z + self.channels(cls.softmax(1)))
        value = value * (0.25 + 0.75 * location.sigmoid()).to(value.dtype)
        out = [
            p2 + self.p2(value).to(p2.dtype),
            p3 + self.p3(F.avg_pool2d(value, 2)).to(p3.dtype),
            *tail,
        ]
        return out, raw

    @staticmethod
    def loss(raw, targets, valid, side):
        # Keep empty tiles. Ignore center collisions that cannot be supervised unambiguously.
        n, _, h, w = raw.shape
        batch = torch.cat(
            [torch.full_like(t["labels"], i) for i, t in enumerate(targets)]
        )
        xywh = torch.cat([t["boxes"] for t in targets]).float()
        labels = torch.cat([t["labels"] for t in targets])
        full = torch.cat([t["full_wh"] for t in targets]).float()
        x, y = (xywh[:, :2] * xywh.new_tensor([w, h])).long().unbind(1)
        idx = (batch * h + y.clamp(0, h - 1)) * w + x.clamp(0, w - 1)
        count = raw.new_zeros(n * h * w).scatter_add_(
            0, idx, torch.ones_like(idx, dtype=raw.dtype)
        )
        at = raw.permute(0, 2, 3, 1)[batch, y.clamp(0, h - 1), x.clamp(0, w - 1)]
        area = full.prod(1).clamp_min(1)
        fraction = ((xywh[:, 2:] * side).prod(1) / area).clamp(0, 1)
        wt = (count[idx] == 1).float() * fraction
        logits = raw[:, 0].reshape(-1)
        target = (count == 1).float()
        mask = count < 2
        if valid is not None:
            grid = unit_grid(h, w, raw.device)
            mask = mask & (grid[None] <= valid[:, None, None, :]).all(-1).reshape(-1)
        focal = (
            F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            * (target - logits.sigmoid()).square()
        )
        center = (focal * mask).sum() / target.sum().clamp_min(n)
        sizes = F.smooth_l1_loss(
            at[:, 1], 0.5 * torch.log2(area / 144.0), reduction="none"
        )
        cats = F.cross_entropy(at[:, 2:], labels, reduction="none")
        denom = wt.sum().clamp_min(1)
        return {
            "dense_center": 0.12 * center,
            "dense_size": 0.08 * (sizes * wt).sum() / denom,
            "dense_category": 0.12 * (cats * wt).sum() / denom,
        }


def unit_grid(h, w, device):
    yy, xx = torch.meshgrid(
        (torch.arange(h, device=device) + 0.5) / h,
        (torch.arange(w, device=device) + 0.5) / w,
        indexing="ij",
    )
    return torch.stack([xx, yy], -1)


class EdgeRead(nn.Module):
    """B. Recompute side evidence for each refined reference, not the initial box only."""

    def __init__(self):
        super().__init__()
        self.fine = project(256, 24)
        self.context = project(256, 24)
        self.register_buffer(
            "axes", torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
        )
        self.query = nn.Linear(256, 24)
        self.score = nn.Sequential(
            nn.Linear(24 * 4 + 2, 64), nn.SiLU(), zero(nn.Linear(64, 256))
        )
        self.box = nn.Sequential(
            nn.Linear(24 * 6 + 2, 64), nn.SiLU(), zero(nn.Linear(64, 256))
        )

    def prepare(self, feats):
        return self.fine(feats[0]), self.context(feats[1])

    def forward(self, q, ref, maps, extent, side, intervention=None):
        center = ref[:, :, :2].float()[:, :, None]
        span = ref[:, :, 2:].float().clamp(2 / side, 1.0)[:, :, None]
        gap = (span * 0.18).clamp_min(1 / side)
        inner = center + (span * 0.5 - gap) * self.axes
        outer = center + (span * 0.5 + gap) * self.axes
        grid = torch.cat([center, inner, outer], dim=2)
        # Fractional coordinates refer to the visible image, not to right/bottom padding.
        valid = ((grid >= 0) & (grid < extent[:, None, None, :])).all(-1)
        samples = sample(maps[0], grid).permute(0, 2, 3, 1)
        samples = samples * valid[..., None]
        core = samples[:, :, 0]
        inside = samples[:, :, 1:5]
        rim = samples[:, :, 5:]
        both = (valid[:, :, 1:5] & valid[:, :, 5:])[..., None]
        signed = (inside - rim) * both
        if intervention == "noside":
            signed = torch.zeros_like(signed)
        semantic = sample(maps[1], grid).permute(0, 2, 3, 1)
        semantic = (semantic * valid[..., None]).sum(2) / valid.sum(
            2, keepdim=True
        ).clamp_min(1)
        size = (span.squeeze(2) * side / 12).log2()
        state = self.query(q)
        interior = inside.sum(2) / valid[:, :, 1:5].sum(2, keepdim=True).clamp_min(1)
        class_delta = self.score(torch.cat([state, core, interior, semantic, size], -1))
        box_delta = self.box(torch.cat([state, core, signed.flatten(2), size], -1))
        return class_delta, box_delta


def align_views(ref, meta, extent, side):
    """[source, destination, query, xy]. All peers are weighted, never re-ranked."""
    xy = ref[..., :2].float()
    shift = (meta[None, :, 1:] - meta[:, None, 1:]).float() / side
    grid = xy[None] + shift[:, :, None, :]
    same = meta[:, None, 0] == meta[None, :, 0]
    other = (meta[:, None, 1:] != meta[None, :, 1:]).any(-1)
    valid = ((grid >= 0) & (grid < extent[:, None, None, :])).all(-1)
    valid = valid & (same & other)[:, :, None]
    home = ((xy >= 0) & (xy < extent[:, None, :])).all(-1)
    return grid, valid & home[None]


class PeerRead(nn.Module):
    """C. Read aligned peer appearance into a decoder query before the heads."""

    def __init__(self):
        super().__init__()
        self.fine = project(256, 16)
        self.semantic = project(256, 16)
        self.query = nn.Linear(256, 32)
        self.key = nn.Linear(32, 32, bias=False)
        self.reliability = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))
        self.value = nn.Sequential(
            nn.Linear(32 * 3, 64), nn.SiLU(), zero(nn.Linear(64, 256))
        )

    def prepare(self, feats):
        return self.fine(feats[0]), self.semantic(feats[1])

    def forward(self, q, ref, maps, meta, extent, side, intervention=None):
        grid, valid = align_views(ref, meta, extent, side)
        # grid_sample batches by source, so no copies of the P2 feature map.
        bank = torch.cat([sample(f, grid) for f in maps], 1).permute(0, 2, 3, 1)
        z = torch.arange(len(q), device=q.device)
        own = bank[z, z]
        if intervention == "self":
            bank = own[None].expand_as(bank)
        half = ref[None, :, :, 2:].float().clamp(2 / side, 1.0) * 0.5
        room = torch.minimum(grid, extent[:, None, None, :] - grid)
        fraction = (room / half).clamp(0, 2)
        geom = torch.cat(
            [
                fraction,
                fraction[z, z][None].expand_as(fraction),
                (half * side / 6).log2().expand_as(fraction),
            ],
            -1,
        )
        projected = self.query(q)
        affinity = (self.key(bank) * projected[None]).float().sum(-1) / (32**0.5)
        confidence = affinity + self.reliability(geom).squeeze(-1).float()
        # Include a fixed null message. With no peer the correction is exactly zero,
        # including AFTER training, even when the projection has acquired a bias.
        safe = confidence.masked_fill(~valid, -1e4)
        null = torch.zeros_like(safe[:1])
        weights = torch.cat([safe, null], 0).softmax(0)[:-1] * valid
        mass = weights.sum(0).unsqueeze(-1)
        peer = (bank * weights[..., None]).sum(0) / mass.clamp_min(1e-6)
        delta = self.value(torch.cat([projected, peer, peer - own], -1)) * mass
        return delta, valid.any(0), mass


class StructuralBUTR(nn.Module):
    """R is an unmodified Pilot BUTR. The others reuse the very same backbone and heads."""

    def __init__(self, arm, weights=None, seed=44):
        super().__init__()
        require(arm in ARMS, "unknown study arm")
        self.arm = arm
        torch.manual_seed(seed)
        base = detr("BUTR", weights)
        self.backbone, self.encoder, self.decoder = (
            base.backbone,
            base.encoder,
            base.decoder,
        )
        # Seed each new block separately to make its initialization identical across arms.
        if "A" in arm:
            torch.manual_seed(seed + 1001)
            self.scale_write = ScaleWrite()
        if "B" in arm:
            torch.manual_seed(seed + 1002)
            self.edge_read = EdgeRead()
        if "C" in arm:
            torch.manual_seed(seed + 1003)
            self.peer_read = PeerRead()
        self.intervention = None
        self.observe = False
        self.observations = []
        self.reset_context()
        if hasattr(self, "edge_read") or hasattr(self, "peer_read"):
            for layer in self.decoder.decoder.layers:
                layer.register_forward_hook(self.on_layer)
        if hasattr(self, "edge_read"):
            for j, heads in enumerate(
                (self.decoder.dec_score_head, self.decoder.dec_bbox_head)
            ):
                for head in heads:
                    head.register_forward_pre_hook(partial(self.inject, j))
            self.decoder.pre_bbox_head.register_forward_pre_hook(
                partial(self.inject, 1)
            )
        torch.manual_seed(seed)

    def reset_context(self):
        self.geometry = self.edge_maps = self.peer_maps = self.mods = None

    def on_layer(self, module, args, q):
        meta, extent, side = self.geometry
        ref = args[1].squeeze(2).detach()
        if self.peer_maps is not None:
            d, ok, mass = self.peer_read(
                q, ref, self.peer_maps, meta, extent, side, self.intervention
            )
            q = q + d.to(q.dtype)
            if self.observe:
                self.record("C", q, d, ok.float().mean(), mass.mean())
        if self.edge_maps is not None:
            self.mods = self.edge_read(
                q, ref, self.edge_maps, extent, side, self.intervention
            )
            if self.observe:
                for key, delta in zip(("B_score", "B_box"), self.mods):
                    self.record(key, q, delta)
        return q

    def inject(self, j, module, args):
        x = args[0]
        return (x + self.mods[j].to(x.dtype), *args[1:])

    @torch.no_grad()
    def record(self, key, x, d, hit=None, mass=None):
        n = torch.linalg.vector_norm
        stats = [n(d.float()) / n(x.float()).clamp_min(1e-7)]
        if hit is not None:
            stats += [hit.detach(), mass.detach()]
        self.observations.append((key, torch.stack(stats).detach().cpu().tolist()))

    def forward(self, x, meta, targets=None, pairs=(), valid=None):
        if self.intervention is not None:
            from .plan import REPLAY

            require(
                not self.training and self.intervention in REPLAY.get(self.arm, ()),
                "unknown or training-time intervention",
            )
        side = x.shape[-1]
        require(
            side == x.shape[-2] and side % 32 == 0,
            "expected square tiles divisible by 32",
        )
        require(
            meta.ndim == 2 and meta.shape == (len(x), 3) and meta.dtype == torch.long,
            "need image id, x, y",
        )
        if valid is None:
            valid = x.new_ones(len(x), 2, dtype=torch.float32)
        feat = self.backbone(x)
        enc = self.encoder(feat, targets, side, side)
        levels = enc["feats"]
        raw = None
        if hasattr(self, "scale_write"):
            before = levels[0]
            levels, raw = self.scale_write(
                feat[0], levels, self.arm != "Aux", self.intervention
            )
            if self.observe:
                self.record("A", before, levels[0] - before)
        try:
            self.geometry = (meta, valid, side)
            if hasattr(self, "edge_read"):
                self.edge_maps = self.edge_read.prepare(levels)
            if hasattr(self, "peer_read") and self.intervention != "off":
                self.peer_maps = self.peer_read.prepare(levels)
            enc["feats"] = levels
            out = self.decoder(enc, targets, None)
        finally:
            self.reset_context()
        losses = {}
        if raw is not None and self.training:
            losses = ScaleWrite.loss(raw, targets, valid, side)
        return out, losses, None
