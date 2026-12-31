"""One center, two candidate sampling scales. Retain the original Adapt losses."""

import torch
from torch import nn
import torch.nn.functional as F
from pilot.scale import up, widths, sample_at

MODES = {"Size": "size", "Half": "half", "LocalGate": "local_gate", "SemGate": "semantic_gate"}


class ScaleChoice(nn.Module):
    def __init__(self, interaction, mode):
        super().__init__()
        if interaction.kind != "adaptive" or hasattr(interaction, "reverse"):
            raise ValueError("use the original Adapt interaction")
        if mode not in ("size", "fixed12", "half", "local_gate", "semantic_gate"):
            raise ValueError(mode)
        self.block, self.mode = interaction, mode
        self.observe = False
        self.last_stats = None
        if mode.endswith("_gate"):
            self.context = nn.Conv2d(256, 8, 1)
            self.selector = nn.Sequential(nn.Conv2d(12, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1))
            nn.init.zeros_(self.selector[-1].weight)
            nn.init.zeros_(self.selector[-1].bias)

    def context_map(self, a, b, d, index, unique):
        # Original LocalGate and SemGate contexts on a common grid.
        ctx = (
            d.detach()
            if self.mode == "semantic_gate"
            else F.adaptive_avg_pool2d(a.detach(), d.shape[-2:])
        )
        return up(self.context(ctx), b).float()

    def adjust_alpha(self, alpha, f):
        return alpha

    def read(self, feats, f):
        a, b, _, d = feats
        n, _, h, w = b.shape
        p = f["obj"].detach().float().sigmoid()
        if p.shape != (n, 1, 2 * h, 2 * w):
            raise ValueError("expected 2:1 ratio")
        # Ties and zero response fallback exactly as in the diagnostic.
        peak, index = F.max_pool2d(p, 2, return_indices=True)
        per_cell = F.pixel_unshuffle(p, 2)
        unique = ((per_cell == peak).sum(1, keepdim=True) == 1) & (peak > 0)
        wh = widths(f["fused"])
        chosen = wh.flatten(2).gather(2, index.flatten(2).expand(-1, 2, -1)).reshape(n, 2, h, w)
        dynamic = torch.where(unique, chosen, up(wh, b))
        if self.mode == "size":
            return p, peak, dynamic, torch.ones_like(peak)
        if self.mode == "fixed12":
            return p, peak, torch.full_like(dynamic, 12.0), torch.zeros_like(peak)
        logwh = (dynamic / 12.0).log2()
        if self.mode == "half":
            alpha = torch.full_like(peak, 0.5)
        else:
            # Both controls use 256 input channels at the same spatial resolution.
            # Only the selector context changes. Original G1 and P5 residual gate remain.
            ctx = self.context_map(a, b, d, index, unique)
            two = per_cell.topk(2, dim=1).values
            margin = two[:, :1] - two[:, 1:]
            alpha = self.selector(torch.cat((ctx, peak, margin, logwh), 1)).float().sigmoid()
        # Detection gradient can reach the selector through grid_sample. It does
        # not alter center scores or width estimates through this route.
        alpha = self.adjust_alpha(alpha, f)
        return p, peak, 12.0 * torch.exp2(alpha * logwh), alpha

    def forward(self, feats, f, tile):
        block = self.block
        a, b, _, d = feats
        n, _, h, w = b.shape
        z = f["z"]
        prob, peak, wh, alpha = self.read(feats, f)
        yy, xx = torch.meshgrid(
            (torch.arange(h, device=b.device) + 0.5) / h,
            (torch.arange(w, device=b.device) + 0.5) / w,
            indexing="ij",
        )
        center = torch.stack((xx, yy), -1)[None, :, :, None, :]
        offset = wh.permute(0, 2, 3, 1).unsqueeze(3) * block.axes / tile

        def ring(radius, outer):
            grid = (center + offset * radius).reshape(n, h, 4 * w, 2)
            margin = 0.5 / z.shape[-1]
            valid = ((grid >= margin) & (grid <= f["extent"] - margin)).all(-1)[:, None].float()
            if outer:
                valid = valid * (1 - sample_at(prob, grid))
            total = valid.reshape(n, 1, h, w, 4).sum(-1)
            val = sample_at(z, grid)
            return (val * valid).reshape(n, -1, h, w, 4).sum(-1) / total.clamp_min(1e-5), total > 0.05

        inside, v = ring(0.25, False)
        outside, u = ring(0.75, True)
        gate = up(block.gate(d), b).float().sigmoid()
        signal = (inside - outside) * v * u * gate * (0.25 + 0.75 * peak)
        output = a + 0.5 * block.out(up(signal, a))
        if self.observe:
            with torch.no_grad():
                av = alpha.detach().float()
                # Alpha starts near .5. Center first to preserve tiny variations.
                offset_alpha = av - 0.5
                valid = (center.squeeze(3) <= f["extent"]).all(-1)[:, None]
                norm = torch.linalg.vector_norm
                self.last_stats = torch.stack(
                    [
                        valid.sum(),
                        (offset_alpha * valid).sum(),
                        (offset_alpha.square() * valid).sum(),
                        (valid & (av < 0.1)).sum(),
                        (valid & (av > 0.9)).sum(),
                        norm(a, dtype=torch.float32).square(),
                        norm(output - a, dtype=torch.float32).square(),
                    ]
                )
        return [output, *feats[1:]]
