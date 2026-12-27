"""
Copied from D-FINE (https://github.com/Peterande/D-FINE)
Copyright(c) 2024 The D-FINE Authors. All Rights Reserved.
"""

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from ...core import register
from .box_ops import box_cxcywh_to_xyxy, generalized_box_iou


@register()
class HungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network

    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    __share__ = [
        "use_focal_loss",
    ]

    def __init__(
        self,
        weight_dict,
        use_focal_loss=False,
        alpha=0.25,
        gamma=2.0,
    ):
        """Creates the matcher

        Params:
            cost_class: This is the relative weight of the classification error in the matching cost
            cost_bbox: This is the relative weight of the L1 error of the bounding box coordinates in the matching cost
            cost_giou: This is the relative weight of the giou loss of the bounding box in the matching cost
        """
        super().__init__()
        self.cost_class = weight_dict["cost_class"]
        self.cost_bbox = weight_dict["cost_bbox"]
        self.cost_giou = weight_dict["cost_giou"]

        self.use_focal_loss = use_focal_loss
        self.alpha = alpha
        self.gamma = gamma


        assert self.cost_class != 0 or self.cost_bbox != 0 or self.cost_giou != 0, (
            "all costs cant be 0"
        )

    @torch.no_grad()
    def forward(self, outputs: Dict[str, torch.Tensor], targets, return_topk=False):
        """Performs the matching

        Params:
            outputs: This is a dict that contains at least these entries:
                 "pred_logits": Tensor of dim [batch_size, num_queries, num_classes] with the classification logits
                 "pred_boxes": Tensor of dim [batch_size, num_queries, 4] with the predicted box coordinates

            targets: This is a list of targets (len(targets) = batch_size), where each target is a dict containing:
                 "labels": Tensor of dim [num_target_boxes] (where num_target_boxes is the number of ground-truth
                           objects in the target) containing the class labels
                 "boxes": Tensor of dim [num_target_boxes, 4] containing the target box coordinates

        Returns:
            A list of size batch_size, containing tuples of (index_i, index_j) where:
                - index_i is the indices of the selected predictions (in order)
                - index_j is the indices of the corresponding selected targets (in order)
            For each batch element, it holds:
                len(index_i) = len(index_j) = min(num_queries, num_target_boxes)
        """

        if not any(len(t["boxes"]) for t in targets):
            key = "indices_o2m" if return_topk else "indices"
            return {key: self._empty(targets)}
        blocks = self._cpu_blocks(outputs, targets)
        matches = [linear_sum_assignment(block) for block in blocks]
        if return_topk:
            return {"indices_o2m": self._top_k(blocks, return_topk, matches)}
        return {"indices": self._indices(matches)}

    @staticmethod
    def _empty(targets):
        return [(torch.empty(0, dtype=torch.int64, device="cpu"),
                 torch.empty(0, dtype=torch.int64, device="cpu")) for _ in targets]

    def _cpu_blocks(self, outputs, targets):
        sizes = [len(t["boxes"]) for t in targets]
        # One device-to-host cost copy. No off-image pairs or padding.
        packed = self._packed_cost(outputs, targets, sizes)
        return torch.nan_to_num(packed.cpu(), nan=1.0).t().split(sizes, dim=1)

    @torch.no_grad()
    def match_layers(self, layers, targets):
        """Share cost construction and transfer, never the assignments, across heads."""
        sizes = [layer["pred_logits"].size(1) for layer in layers]
        count = sum(len(t["boxes"]) for t in targets)
        layouts = {(layer["pred_logits"].shape[-1], layer["pred_logits"].dtype,
                    layer["pred_boxes"].dtype) for layer in layers}
        # Avoid dtype promotion for unlike heads and bound simultaneous temporaries
        # for dense scenes. One layer still packs its own same-image costs.
        if len(layouts) != 1 or len(layers) < 2 or sum(sizes)*count > 262144:
            return [self(layer, targets)["indices"] for layer in layers]
        if not count:
            return [self._empty(targets) for _ in layers]
        merged = {key: torch.cat([layer[key] for layer in layers], dim=1)
                  for key in ("pred_logits", "pred_boxes")}
        blocks = self._cpu_blocks(merged, targets)
        per_image = [block.split(sizes, dim=0) for block in blocks]
        return [self._indices([linear_sum_assignment(cost) for cost in head])
                for head in zip(*per_image)]

    def _packed_cost(self, outputs, targets, sizes):
        """Return [sum(T_i), Q]. Row t uses only queries from the owner of target t."""
        logits = outputs["pred_logits"]
        labels = torch.cat([t["labels"] for t in targets])
        target_boxes = torch.cat([t["boxes"] for t in targets])
        # Sizes are already known on the host. No device read or per-image synchronization.
        owners = torch.tensor(
            [i for i, count in enumerate(sizes) for _ in range(count)], dtype=torch.long,
            device="cpu"
        ).to(logits.device, non_blocking=True)
        prob = logits.sigmoid() if self.use_focal_loss else logits.softmax(-1)
        prob = prob.transpose(1, 2)[owners, labels]
        if self.use_focal_loss:
            neg = (1 - self.alpha) * (prob**self.gamma) * (-(1 - prob + 1e-8).log())
            pos = self.alpha * ((1 - prob) ** self.gamma) * (-(prob + 1e-8).log())
            cost_class = pos - neg
        else:
            cost_class = -prob

        # Each of the T independent batches contains Q queries and exactly one GT.
        boxes = outputs["pred_boxes"].index_select(0, owners)
        gt = target_boxes.unsqueeze(1)
        cost_bbox = torch.cdist(boxes, gt, p=1).squeeze(-1)
        cost_giou = -generalized_box_iou(
            box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(gt)
        ).squeeze(-1)
        return self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou

    @staticmethod
    def _indices(matches):
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
                for i, j in matches]

    def get_top_k_matches(self, C, sizes, k=1, initial_indices=None):
        # Accept the original [B, Q, sum(T_i)] layout for direct callers too.
        blocks = [c[i] if C.ndim == 3 else c for i, c in enumerate(C.split(sizes, -1))]
        return self._top_k(blocks, k, initial_indices)

    def _top_k(self, blocks, k, initial_indices):
        rounds = []
        for i in range(k):
            matches = initial_indices if i == 0 and initial_indices is not None else [
                linear_sum_assignment(block) for block in blocks
            ]
            rounds.append(self._indices(matches))
            if i + 1 < k:
                for block, pair in zip(blocks, matches):
                    # Preserve the original row masking policy for one-to-many training.
                    block[np.stack(pair)] = 1e6
        return [(torch.cat([r[j][0] for r in rounds]), torch.cat([r[j][1] for r in rounds]))
                for j in range(len(blocks))]
