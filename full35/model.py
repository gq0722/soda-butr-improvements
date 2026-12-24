"""A shared BUTR baseline and a scale/edge/query adaptation. No GT in inference."""
import torch
from torch import nn
from torch.nn import functional as F

from aligned30.models import detr
from soda_formal.base import criterion
from soda_formal.routing import scale_loss
from src.zoo.models import BUTRTransformer

ARMS = ('BUTR', 'FUSION')


def seam_distance(flags, h, w):
    # Exclude real image borders from the artificial seam mask.
    y, x = torch.meshgrid((torch.arange(h, device=flags.device)+.5)/h,
                          (torch.arange(w, device=flags.device)+.5)/w, indexing='ij')
    d = torch.stack((x, 1-x, y, 1-y))
    return torch.where(flags[:, :, None, None].bool(), d, 1.).amin(1, keepdim=True)


class Context(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.fine = nn.Conv2d(256, c, 1)
        self.mid = nn.Conv2d(256, c, 1)
        self.semantic = nn.Conv2d(256, 1, 1)
        self.global_gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(256,c,1), nn.Sigmoid())
        self.local = nn.ModuleList(nn.Conv2d(c,c,3,padding=d,dilation=d,groups=c) for d in (1,2,3))
        self.route = nn.Conv2d(c,3,1)
        self.scale = nn.Conv2d(c,3,1)
        self.cut = nn.Conv2d(c+1,1,1)
        self.mix = nn.Conv2d(2*c,256,1,bias=False)
        self.gain = nn.Parameter(torch.zeros(()))
        self.slope = nn.Parameter(torch.ones(1,c,1,1))

    def forward(self, feats, flags):
        p2,p3,_,p5 = feats
        h,w = p2.shape[-2:]
        def up(z):
            return F.interpolate(z, size=(h,w), mode='bilinear', align_corners=False)
        z = self.fine(p2)
        mid = up(self.mid(p3))
        g = up(self.semantic(p5)).sigmoid()
        a = torch.tanh((z+mid)*self.slope.to(z.dtype))
        weights = self.route(a).softmax(1)
        detail = sum(layer(a)*weights[:,i:i+1] for i,layer in enumerate(self.local))
        joint = a + detail*self.global_gate(p5)
        scale = self.scale(joint)
        seam = (1-seam_distance(flags,h,w)*32).clamp(0,1).to(z.dtype)
        cut = self.cut(torch.cat([joint,seam],1))
        # Suppress artificial contours only near internal cuts. Preserve the identity path.
        trust = 1-seam*cut.detach().sigmoid()
        posterior = scale.detach().float().softmax(1)
        tiny = posterior[:,1:2].to(z.dtype)
        edge = z-F.avg_pool2d(z,3,1,1,count_include_pad=False)
        pos = (g+.5*tiny)*trust*edge
        neg = (1-g)*(detail-mid)
        delta = self.mix(torch.cat([pos,neg],1))
        new = p2 + .5*self.gain.tanh()*delta.to(p2.dtype)
        priority = (posterior[:,1:2]+.35*posterior[:,2:3])*trust.float()
        return [new,p3,feats[2],p5], scale, cut, priority


class PriorityDecoder(BUTRTransformer):
    """Re-rank the existing budget. Return original scores to the detection loss."""
    def _select_topk(self, memory, outputs_logits, outputs_anchors_unact, topk):
        if self.hint is None:
            return super()._select_topk(memory,outputs_logits,outputs_anchors_unact,topk)
        score = outputs_logits.detach().float().amax(-1)
        hint = self.hint.flatten(1)
        score[:,:hint.shape[1]] += self.strength*hint
        score.masked_fill_(~torch.isfinite(outputs_anchors_unact[...,0]), -torch.inf)
        idx = score.topk(topk,dim=1).indices
        def pick(t):
            return t.gather(1,idx.unsqueeze(-1).expand(-1,-1,t.size(-1)))
        return pick(memory),pick(outputs_logits),pick(outputs_anchors_unact)


def center_maps(targets,h,w,device):
    # Build on CPU, while annotations are still on the host. Ignore collisions.
    label = torch.zeros(len(targets),h*w,dtype=torch.long)
    cut = torch.full((len(targets),h*w),-1.)
    for i,t in enumerate(targets):
        b = t['boxes']
        at = (b[:,1]*h).long().clamp(0,h-1)*w+(b[:,0]*w).long().clamp(0,w-1)
        ids,n = at.unique(return_counts=True)
        label[i,at] = 1+(t['original_area']>144).long()
        cut[i,at] = (t['visible']==0).any(1).float()
        label[i,ids[n>1]] = -100
        cut[i,ids[n>1]] = -1
    return (label.view(-1,h,w).to(device,non_blocking=True),
            cut.view(-1,h,w).to(device,non_blocking=True))


def group_rank(pred,targets):
    # Independent candidate lists for each intermediate decoder layer and GT.
    # Localisation quality is detached. No auxiliary positives at the final layer.
    layers = pred['aux_outputs']
    owner = [i for i,t in enumerate(targets) for _ in range(len(t['labels']))]
    if not owner:
        return pred['pred_logits'].new_zeros((),dtype=torch.float32)
    gt = torch.cat([t['boxes'] for t in targets]).float()[:,None]
    cat = torch.cat([t['labels'] for t in targets])
    ids = torch.tensor(owner,device=gt.device)
    area = torch.cat([t['original_area'] for t in targets])
    visible = gt[:,0,2:].prod(-1)*800**2/area.clamp_min(1)
    weight = visible.clamp(.1,1.)*(1+.5*(area<=144))
    losses = []
    for p in layers:
        boxes = p['pred_boxes'].detach().float()[ids]
        logits = p['pred_logits'].float()[ids,:,cat]
        def bounds(b):
            return b[...,:2]-b[...,2:]/2,b[...,:2]+b[...,2:]/2
        l,r = bounds(boxes)
        u,v = bounds(gt)
        inter = (torch.minimum(r,v)-torch.maximum(l,u)).clamp_min(0).prod(-1)
        iou = inter/(boxes[...,2:].prod(-1)+gt[...,2:].prod(-1)-inter).clamp_min(1e-9)
        distance = ((boxes[...,:2]-gt[...,:2])/gt[...,2:].clamp_min(4/800)).square().sum(-1)
        quality = .75*iou+.25*torch.exp(-.5*distance)
        idx = (quality+.05*logits.detach().sigmoid()).topk(4,dim=-1).indices
        q = quality.gather(1,idx)
        expected = (q/.15).softmax(-1)
        scores = logits.gather(1,idx).log_softmax(-1)
        kl = F.kl_div(scores,expected,reduction='none').sum(-1)
        losses.append((kl*q.amax(-1)*weight).sum()/weight.sum().clamp_min(1))
    return torch.stack(losses).mean()


class Fusion(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.backbone,self.encoder = base.backbone,base.encoder
        self.decoder = PriorityDecoder(num_classes=9,feat_channels=[256]*4,feat_strides=[4,8,16,32],
            num_points=[4]*4,num_levels=4,num_layers=3,num_queries=600,num_denoising=0,
            min_num_select=250,max_num_select=500,budget_train_safety=1.,budget_eval_safety=1.,
            budget_bins=(250,500))
        self.decoder.load_state_dict(base.decoder.state_dict(),strict=True)
        self.context = Context()
        self.strength = .65

    def forward(self,x,flags,targets=None):
        enc = self.encoder(self.backbone(x),targets,*x.shape[-2:])
        feats,scale,cut,hint = self.context(enc['feats'],flags)
        enc['feats'] = feats
        self.decoder.hint = hint if self.strength else None
        self.decoder.strength = self.strength
        try:
            pred = self.decoder(enc,targets,None)
        finally:
            self.decoder.hint = None
        return pred, (scale,cut), None


def auxiliary(pred,out,maps,targets):
    scale,cut = out
    y,t = maps
    loss = F.binary_cross_entropy_with_logits(cut[:,0].float(),t.clamp_min(0),reduction='none')
    seam = (loss*(t>=0)).sum()/(t>=0).sum().clamp_min(1)
    return dict(scale=.10*scale_loss(scale,y),cut=.04*seam,rank=.08*group_rank(pred,targets))


def build(arm,weights,device):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(42)
    model = detr('BUTR',weights)
    if arm=='FUSION':
        model = Fusion(model)
    model.to(device)
    groups = [list(model.backbone.parameters()),
              [p for n,p in model.named_parameters() if not n.startswith('backbone.')]]
    opt = torch.optim.AdamW([dict(params=g,lr=lr) for g,lr in zip(groups,(2e-5,2e-4))],
                            weight_decay=.000065,fused=device=='cuda')
    return model,criterion().to(device),opt
