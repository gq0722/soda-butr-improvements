"""Scale-conditioned P2 detail routing for the local four-level DETR interface.

Research variant, not a TSC-DETR reproduction. Inputs: normalized visible
cxcywh per tile and aligned original pixel areas (training only).
"""
import torch
from torch import nn
import torch.nn.functional as F


class DetailRouter(nn.Module):
    modes = ("G0", "G1", "G2", "G3v", "G3o", "G3m")

    def __init__(self, mode, channels=256):
        super().__init__()
        if mode not in self.modes:
            raise ValueError(mode)
        self.mode = mode
        if mode != "G0":
            self.guide = nn.Conv2d(channels, 1, 1)
            nn.init.zeros_(self.guide.weight)
            nn.init.zeros_(self.guide.bias)
        if mode in self.modes[2:]:
            self.scale = nn.Conv2d(channels, 3, 1)
        if mode in self.modes[3:]:
            self.tiny_gain = nn.Parameter(torch.zeros(()))

    def forward(self, feats):
        if len(feats) != 4:
            raise ValueError("Expected P2, P3, P4, P5")
        if self.mode == "G0":
            return feats, None
        fine, coarse = feats[0], feats[-1]
        gate = F.interpolate(self.guide(coarse), size=fine.shape[-2:],
                             mode="bilinear", align_corners=False).tanh()
        logits = self.scale(fine) if hasattr(self, "scale") else None
        if hasattr(self, "tiny_gain"):
            q = logits.detach().softmax(1)[:, 1:2]
            if self.mode == "G3m":
                q = q.mean((2, 3), keepdim=True)
            gate = (1-q)*gate + q*self.tiny_gain.tanh()
        residual = fine - F.avg_pool2d(fine, 3, 1, 1, count_include_pad=False)
        return [fine + 0.5*gate*residual, *feats[1:]], logits


@torch.no_grad()
def center_labels(logits, targets, image_hw, use_visible=False):
    """0 non-center, 1 tiny, 2 other; ignore multiple centers at the same cell."""
    n, _, h, w = logits.shape
    if len(targets) != n:
        raise ValueError("One target record required per tile")
    out = torch.zeros((n,h*w), dtype=torch.long, device=logits.device)
    for row, target in zip(out, targets):
        boxes = target["boxes"].to(device=logits.device, dtype=torch.float32)
        if boxes.ndim != 2 or boxes.shape[1] != 4 or not torch.isfinite(boxes).all():
            raise ValueError("Expected finite [N,4] cxcywh")
        if (boxes<0).any() or (boxes>1).any() or (boxes[:,2:]<=0).any():
            raise ValueError("Expected normalized visible boxes")
        if use_visible:
            # Fixed 800x800 experiment, no scaling augmentation.
            area = (boxes[:,2]*image_hw[1]).round() * (boxes[:,3]*image_hw[0]).round()
        else:
            area = target["original_area"].to(device=logits.device,dtype=torch.float32)
        if area.shape != (len(boxes),) or not torch.isfinite(area).all() or (area<=0).any():
            raise ValueError("Invalid area or mismatched target order")
        idx = (boxes[:,1]*h).long().clamp_max(h-1)*w + (boxes[:,0]*w).long().clamp_max(w-1)
        ids, inv, counts = idx.unique(return_inverse=True, return_counts=True)
        single = counts[inv] == 1
        row[idx[single]] = 1 + (area[single]>144).long()
        row[ids[counts>1]] = -100
    return out.view(n,h,w)


def scale_loss(logits, labels):
    # Equal weight for centers and non-centers when both exist. Empty tiles are valid.
    losses = F.cross_entropy(logits.float(), labels, reduction="none", ignore_index=-100)
    groups = [(labels>0), (labels==0)]
    means = [(losses*m).sum()/m.sum().clamp_min(1) for m in groups]
    return sum(means) / torch.stack([m.any() for m in groups]).sum().clamp_min(1)


class GuidedDetector(nn.Module):
    """Wrap an initialized local BUTR container; build the optimizer after wrapping."""
    def __init__(self, base, mode):
        super().__init__()
        self.backbone, self.encoder, self.decoder = base.backbone, base.encoder, base.decoder
        if list(self.encoder.out_strides) != [4,8,16,32]:
            raise ValueError("Only for a four-level P2-P5 model")
        self.router = DetailRouter(mode, self.encoder.hidden_dim)

    def forward(self, x, targets=None, epoch=None):
        hw = x.shape[-2:]
        encoded = self.encoder(self.backbone(x), targets, *hw)
        encoded["feats"], logits = self.router(encoded["feats"])
        pred = self.decoder(encoded, targets, epoch)
        aux = None
        if self.training and logits is not None:
            labels = center_labels(logits, targets, hw, self.router.mode == "G3v")
            aux = scale_loss(logits, labels)
        return pred, aux
