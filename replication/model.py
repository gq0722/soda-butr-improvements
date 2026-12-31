"""Frozen same-weight interventions and a separately trainable matched local control."""

import torch
import torch.nn.functional as F
from choice.model import ScaleChoice


class CenterGate(ScaleChoice):
    """Read the local feature and width from the same winning P2 cell."""

    def __init__(self, block):
        super().__init__(block, "local_gate")

    def context_map(self, a, b, d, index, unique):
        # Project before gathering to avoid materializing a full 256-channel P3 map.
        p = self.context(a.detach())
        n, c = p.shape[:2]
        selected = p.flatten(2).gather(2, index.flatten(2).expand(-1, c, -1))
        return torch.where(unique, selected.reshape(n, c, *b.shape[-2:]), F.avg_pool2d(p, 2)).float()


class FrozenGate(ScaleChoice):
    """Only alpha changes. The learned weights and the dynamic size readout are fixed."""

    def __init__(self, block, mean):
        super().__init__(block, "local_gate")
        self.mean = mean
        self.rule = "native"
        self.last = None

    def adjust_alpha(self, alpha, f):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("frozen inference only")
        self.last = alpha
        if self.rule == "native":
            return alpha
        if self.rule == "global":
            return torch.full_like(alpha, self.mean)
        if self.rule == "half":
            return torch.full_like(alpha, 0.5)
        if self.rule != "tile":
            raise ValueError(self.rule)
        h, w = alpha.shape[-2:]
        yy, xx = torch.meshgrid(
            (torch.arange(h, device=alpha.device) + 0.5) / h,
            (torch.arange(w, device=alpha.device) + 0.5) / w,
            indexing="ij",
        )
        valid = (torch.stack((xx, yy), -1)[None] <= f["extent"]).all(-1)[:, None]
        avg = (alpha * valid).sum((2, 3), keepdim=True) / valid.sum((2, 3), keepdim=True).clamp_min(1)
        return avg.expand_as(alpha)
