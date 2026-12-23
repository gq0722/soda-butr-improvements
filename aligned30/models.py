"""Adapters for a common tile stream and the existing image-space evaluator."""
from pathlib import Path
import torch
from torch import nn

from soda_formal.base import criterion
from soda_formal.data import digest
from soda_formal.guard import REPO
from soda_formal.model import Detector
from soda_formal.routing import DetailRouter

YOLO=('Y11','YP2')
MODES=YOLO+('G0','BUTR','Q300','BG25','G1','G2','G3v','G3o','G3m','H11','H00','H10','H01','K1')
Y_SHA='85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5'
Y_URL='https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt'
Y_VERSION='8.3.230'


def detr(mode,pre):
    base='G0' if mode in ('G1','G2','Q300','BG25','BUTR') else mode
    m=Detector(base,pre)
    if mode in ('G1','G2'):
        m.router=DetailRouter(mode)
    if mode=='Q300':
        m.decoder.num_queries=300
    if mode=='BUTR':
        # Preserve the G0 initialization, including nine-class classifier heads.
        from src.zoo.models import BUTRTransformer
        dec=BUTRTransformer(num_classes=9,feat_channels=[256]*4,feat_strides=[4,8,16,32],
                            num_points=[4]*4,num_levels=4,num_layers=3,num_queries=600,
                            num_denoising=0,min_num_select=250,max_num_select=500,
                            budget_train_safety=1.,budget_eval_safety=1.,budget_bins=(250,500))
        dec.load_state_dict(m.decoder.state_dict(),strict=True)
        m.decoder=dec
    return m


class EmptyPair(nn.Module):
    """Only reduce VFL terms for two completely empty tiles. All tiles still pass through."""
    def __init__(self,fn):
        super().__init__()
        self.fn=fn

    def forward(self,pred,targets):
        values=self.fn(pred,targets)
        if any(len(t['labels']) for t in targets):return values
        if 'loss_vfl' not in values:raise RuntimeError('missing classification loss')
        return {k:v*.25 if k.startswith('loss_vfl') else v for k,v in values.items()}


class YoloAdapter(nn.Module):
    def __init__(self,mode,weights):
        super().__init__()
        import ultralytics
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils import DEFAULT_CFG
        if ultralytics.__version__!=Y_VERSION:raise ValueError('expected ultralytics=='+Y_VERSION)
        if digest(weights)!=Y_SHA:raise ValueError('wrong yolo11s.pt')
        cfg='yolo11s.yaml' if mode=='Y11' else str(REPO/'configs/models/yolo11s-p2-soda.yaml')
        self.net=DetectionModel(cfg,nc=9,verbose=False)
        self.net.args=DEFAULT_CFG
        # Load only the identical prefix of both models, with the same hash-pinned asset.
        src=torch.load(weights,map_location='cpu',weights_only=False)['model'].float().state_dict()
        own=self.net.state_dict()
        common=[k for k in own if int(k.split('.')[1])<=16]
        if len(common)<100 or any(k not in src or src[k].shape!=own[k].shape for k in common):
            raise ValueError('unmatched YOLO layers 0-16')
        own.update({k:src[k] for k in common})
        self.net.load_state_dict(own,strict=True)
        expect=[8.,16.,32.] if mode=='Y11' else [4.,8.,16.]
        if self.net.stride.tolist()!=expect:raise ValueError('wrong YOLO stride')
        print('YOLO transferred',len(common),'strides',expect,flush=True)

    def forward(self,x,flags,targets=None):
        out=self.net(x)
        if self.training:return out,{},None
        # Ultralytics returns decoded pixel cxcywh and probabilities. No extra tile NMS.
        boxes,probs=out[0].transpose(1,2).float().split((4,9),dim=-1)
        if not torch.isfinite(probs).all():raise ValueError('nonfinite YOLO scores')
        return dict(pred_boxes=boxes/x.shape[-1],pred_logits=torch.logit(probs,eps=1e-7)),{},None


class YoloLoss(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.loss_fn=model.net.init_criterion()

    def forward(self,features,targets):
        labels=torch.cat([t['labels'] for t in targets])
        batch=dict(cls=labels[:,None].float(),bboxes=torch.cat([t['boxes'] for t in targets]),
                   batch_idx=torch.cat([torch.full_like(t['labels'],i) for i,t in enumerate(targets)]))
        # The Ultralytics loss multiplies the terms by batch size.
        loss,_=self.loss_fn(features,batch)
        return dict(yolo=loss.sum()/len(targets))


def build(mode,path,dev):
    if mode not in MODES:raise ValueError(mode)
    if mode in YOLO:
        model=YoloAdapter(mode,path).to(dev)
        loss=YoloLoss(model)
        backbone=list(model.net.model[:11].parameters())
    else:
        model=detr(mode,path).to(dev)
        loss=criterion()
        if mode=='BG25':loss=EmptyPair(loss)
        backbone=list(model.backbone.parameters())
    ids=set(map(id,backbone))
    rest=[p for p in model.parameters() if id(p) not in ids]
    opt=torch.optim.AdamW([dict(params=backbone,lr=2e-5),dict(params=rest,lr=2e-4)],
                          weight_decay=.000065,foreach=False)
    return model,loss.to(dev),opt


def training(model):
    model.train()
    for name,m in model.named_modules():
        if isinstance(m,nn.modules.batchnorm._BatchNorm):
            # Fresh YOLO layers need statistics. Use identical microbatches of two for both.
            if isinstance(model,YoloAdapter) and int(name.split('.')[2])>16:continue
            m.eval()
