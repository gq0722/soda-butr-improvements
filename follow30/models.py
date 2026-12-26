"""Single-change comparisons relative to G1, G2 and BUTR."""
import torch
from torch import nn
from torch.nn import functional as F
from aligned30.models import detr
from soda_formal.base import criterion
from soda_formal.model import EdgeBlock, visibility_loss
from soda_formal.routing import DetailRouter, center_labels, scale_loss
from src.zoo.models import DFINETransformer

# Candidate, reference for the P5 seed repeats. Compare the query bias to G2 as well.
BASE = {'G1Q300':'G1','G1Edge':'G1','G1Rank':'G1','BUTRG1':'BUTR'}
DYNAMIC = ('BUTR','BUTRG1')


class Ranked(DFINETransformer):
    hint = None
    used = False

    def _select_topk(self, memory, outputs_logits, outputs_anchors_unact, topk):
        if self.hint is None:
            return super()._select_topk(memory,outputs_logits,outputs_anchors_unact,topk)
        self.used = True
        # Offset only valid P2 candidates. Do not change any output logits or the budget.
        score = outputs_logits.detach().amax(-1).float()
        prior = self.hint.flatten(1)
        fine = score[:,:prior.size(1)]
        fine.add_(prior*torch.isfinite(outputs_anchors_unact[:,:prior.size(1),0]))
        idx = score.topk(topk,dim=-1).indices
        def pick(t):
            return t.gather(1,idx.unsqueeze(-1).expand(-1,-1,t.size(-1)))
        return pick(memory),pick(outputs_logits),pick(outputs_anchors_unact)


class Extra(nn.Module):
    def __init__(self, mode, weights):
        super().__init__()
        base = detr('G1' if mode=='G1Edge' else 'G2',weights)
        self.backbone,self.encoder,self.router = base.backbone,base.encoder,base.router
        self.strength = .65
        if mode=='G1Edge':
            self.edge = EdgeBlock('H11')
            self.decoder = base.decoder
        else:
            self.edge = None
            with torch.random.fork_rng(devices=[]):
                self.decoder = Ranked(num_classes=9,feat_channels=[256]*4,feat_strides=[4,8,16,32],
                    num_points=[4]*4,num_levels=4,num_layers=3,num_queries=600,num_denoising=0)
            self.decoder.load_state_dict(base.decoder.state_dict(),strict=True)

    def forward(self,x,flags,targets=None):
        enc = self.encoder(self.backbone(x),targets,*x.shape[-2:])
        feats = enc['feats']
        out,logits = self.router(feats)
        aux,scores = {},None
        if self.edge is not None:
            guide = F.interpolate(self.router.guide(feats[-1]),size=feats[0].shape[-2:],
                                  mode='bilinear',align_corners=False).tanh()
            # H11 uses (0.5+q). Use gain 1 here to isolate the edge branch from G3o.
            delta,scores = self.edge(feats[0],guide,.5,flags)
            out[0] = out[0]+delta
        else:
            self.decoder.used = False
            self.decoder.hint = (logits.detach().float().softmax(1)[:,1]*self.strength
                                 if self.strength else None)
        enc['feats'] = out
        try:
            pred = self.decoder(enc,targets,None)
            if self.edge is None and self.strength and not self.decoder.used:
                raise RuntimeError('query selection hook was bypassed')
        finally:
            if self.edge is None:
                self.decoder.hint = None
        if self.training:
            labels = center_labels(logits if scores is None else scores,targets,x.shape[-2:])
            pairs = range(0,len(targets),2)
            if scores is not None:
                aux['edge'] = sum(visibility_loss(scores[i:i+2],targets[i:i+2],labels[i:i+2])
                                  for i in pairs)/len(pairs)
            else:
                aux['scale'] = sum(scale_loss(logits[i:i+2],labels[i:i+2]) for i in pairs)/len(pairs)
        return pred,aux,scores


def model_for(mode,weights):
    if mode=='G1Q300':
        model = detr('G1',weights)
        model.decoder.num_queries = 300
    elif mode=='BUTRG1':
        model = detr('BUTR',weights)
        model.router = DetailRouter('G1')
    elif mode in ('G1Rank','G1Edge'):
        model = Extra(mode,weights)
    elif mode in ('G0','G1','G2','G3o','G3m','H11','Q300','BG25','BUTR'):
        model = detr(mode,weights)
    else:
        raise ValueError(mode)
    return model


def build(mode,weights,device):
    model = model_for(mode,weights).to(device)
    backbone = list(model.backbone.parameters())
    ids = set(map(id,backbone))
    rest = [p for p in model.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([dict(params=backbone,lr=2e-5),dict(params=rest,lr=2e-4)],
                            weight_decay=.000065,foreach=False)
    return model,criterion().to(device),opt
