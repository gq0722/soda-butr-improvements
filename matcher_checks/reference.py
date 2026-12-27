"""Test oracle for the dense matcher used at 0ff8f0e."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from src.zoo.models import HungarianMatcher
from src.zoo.models.box_ops import box_cxcywh_to_xyxy


def reference_giou(a, b):
    # Use the original unbatched operations, independently of the new broadcasting.
    from torchvision.ops.boxes import box_area
    assert (a[:, 2:] >= a[:, :2]).all()
    assert (b[:, 2:] >= b[:, :2]).all()
    area1, area2 = box_area(a), box_area(b)
    lower = torch.max(a[:, None, :2], b[:, :2])
    upper = torch.min(a[:, None, 2:], b[:, 2:])
    span = (upper-lower).clamp(min=0)
    intersection = span[:, :, 0]*span[:, :, 1]
    union = area1[:, None]+area2-intersection
    iou = intersection/union
    lower = torch.min(a[:, None, :2], b[:, :2])
    upper = torch.max(a[:, None, 2:], b[:, 2:])
    span = (upper-lower).clamp(min=0)
    cover = span[:, :, 0]*span[:, :, 1]
    return iou-(cover-union)/cover


class Dense(HungarianMatcher):
    match_layers = None

    def matrix(self, outputs, targets):
        b, q = outputs['pred_logits'].shape[:2]
        logits = outputs['pred_logits'].flatten(0, 1)
        prob = logits.sigmoid() if self.use_focal_loss else logits.softmax(-1)
        boxes = outputs['pred_boxes'].flatten(0, 1)
        labels = torch.cat([t['labels'] for t in targets])
        gt = torch.cat([t['boxes'] for t in targets])
        p = prob[:, labels]
        if self.use_focal_loss:
            neg = (1-self.alpha)*(p**self.gamma)*(-(1-p+1e-8).log())
            pos = self.alpha*((1-p)**self.gamma)*(-(p+1e-8).log())
            cls = pos-neg
        else:
            cls = -p
        l1 = torch.cdist(boxes, gt, p=1)
        giou = -reference_giou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(gt))
        cost = self.cost_bbox*l1 + self.cost_class*cls + self.cost_giou*giou
        return cost.view(b, q, -1)

    @torch.no_grad()
    def forward(self, outputs, targets, return_topk=False):
        matrix = torch.nan_to_num(self.matrix(outputs, targets).cpu(), nan=1.)
        sizes = [len(t['boxes']) for t in targets]
        rounds = []
        for _ in range(return_topk or 1):
            raw = [linear_sum_assignment(c[i]) for i, c in enumerate(matrix.split(sizes, -1))]
            pairs = [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
                     for i, j in raw]
            if not return_topk:
                return {'indices': pairs}
            rounds.append(pairs)
            for c, pair in zip(matrix.split(sizes, -1), raw):
                c[:, np.stack(pair)] = 1e6
        return {'indices_o2m': [(torch.cat([r[j][0] for r in rounds]), torch.cat([r[j][1] for r in rounds]))
                                for j in range(len(sizes))]}


def fixture(sizes, q, device):
    return (dict(pred_logits=torch.randn(len(sizes), q, 9, device=device),
                 pred_boxes=torch.rand(len(sizes), q, 4, device=device)),
            [dict(labels=torch.randint(9, (n,), device=device), boxes=torch.rand(n, 4, device=device))
             for n in sizes])


WEIGHTS = dict(cost_class=2, cost_bbox=5, cost_giou=2)
