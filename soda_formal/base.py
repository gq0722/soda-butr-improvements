from src.nn.backbone.hgnetv2 import HGNetv2
from src.zoo.models import (BUTR, HybridEncoder, DFINETransformer,
                            DomeCriterion, HungarianMatcher)


def make_base():
    return BUTR(
        HGNetv2("B0", return_idx=[0,1,2,3], freeze_at=-1, freeze_norm=False,
                use_lab=True, pretrained=False),
        HybridEncoder(in_channels=[64,256,512,1024], feat_strides=[4,8,16,32],
                      use_encoder_idx=[3], use_deformable=False, num_feature_levels=4,
                      expansion=0.5, depth_mult=0.34, hidden_dim=256),
        DFINETransformer(num_classes=9, feat_channels=[256]*4,
                         feat_strides=[4,8,16,32], num_points=[4]*4, num_levels=4,
                         num_layers=3, num_queries=600, num_denoising=0))


def criterion():
    matcher = HungarianMatcher(dict(cost_class=2, cost_bbox=5, cost_giou=2),use_focal_loss=True)
    return DomeCriterion(matcher,dict(loss_vfl=1,loss_bbox=5,loss_giou=2,
                                      loss_fgl=0.15,loss_ddf=1.5),
                         ["vfl","boxes","local"],alpha=0.75,num_classes=9)
