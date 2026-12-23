"""Four-level local D-FINE ablations. No annotations are inputs to prediction."""
import hashlib
import torch
import torch.nn.functional as F
from torch import nn
from .routing import DetailRouter, center_labels, scale_loss
from .base import make_base

MODES = ('G0','G3v','G3o','G3m','H11','H11v','H00','H01','H10','K1')
PRETRAIN_SHA='e7300227f028890700dbcf5cc05bbad2247f9745986e3c418a80ec3a33a3de7b'


def load_shared(base, path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PRETRAIN_SHA:
        raise ValueError('Unexpected VisDrone checkpoint')
    weights=torch.load(path,weights_only=True,map_location='cpu')['model']
    skip={f'decoder.{s}.{v}' for s in ['enc_score_head']+[f'dec_score_head.{i}' for i in range(3)]
          for v in ('weight','bias')}
    own=base.state_dict()
    transferable={k:weights[k] for k,v in own.items() if k not in skip
                  and k in weights and v.shape==weights[k].shape}
    if set(own)-set(transferable)!=skip:
        raise ValueError('Unexpected checkpoint/key mismatch')
    status=base.load_state_dict(transferable,strict=False)
    if set(status.missing_keys)!=skip:raise RuntimeError('transfer failed')
    print('VisDrone compatible tensors',len(transferable),'new class tensors',len(skip),flush=True)


def directional(z):
    p=F.pad(z,(1,1,1,1),mode='replicate')
    vert=(p[:,:,:-2]+2*p[:,:,1:-1]+p[:,:,2:])*0.25
    hor=(p[:,:,:,:-2]+2*p[:,:,:,1:-1]+p[:,:,:,2:])*0.25
    return torch.stack([e-z for e in (vert[:,:,:,:-2],vert[:,:,:,2:],hor[:,:,:-2],hor[:,:,2:])],1)


def visibility_loss(scores, targets, centers):
    n,_,h,w=scores.shape
    target=torch.full((n,h,w,4),-1.,device=scores.device)
    for i,t in enumerate(targets):
        x,y=t['boxes'][:,:2].unbind(1)
        x=(x*w).long().clamp_max(w-1)
        y=(y*h).long().clamp_max(h-1)
        valid=centers[i,y,x]>0
        target[i,y[valid],x[valid]]=t['visible'][valid]
    target=target.permute(0,3,1,2)
    loss=F.binary_cross_entropy_with_logits(scores.float(),target.clamp_min(0),reduction='none')
    # Equal weight to non-empty classes within each direction, then to valid directions.
    masks=torch.stack((target==0,target==1))
    counts=masks.sum((1,3,4))
    avg=(masks*loss).sum((1,3,4))/counts.clamp_min(1)
    per_side=avg.sum(0)/(counts>0).sum(0).clamp_min(1)
    return per_side.sum()/(counts.sum(0)>0).sum().clamp_min(1)


class EdgeBlock(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode=mode
        self.reduce=nn.Conv2d(256,16,1)
        self.visibility=nn.Sequential(nn.Conv2d(25,16,1),nn.SiLU(),nn.Conv2d(16,4,1))
        self.project=nn.Conv2d(64,256,1,bias=False)
        self.beta=nn.Parameter(torch.zeros(()))

    def forward(self, fine, guide, q, internal):
        z=self.reduce(fine)
        _,_,h,w=z.shape
        if internal is None or internal.shape!=(len(z),4):
            raise ValueError('L,R,T,B internal-cut flags required')
        y,x=torch.meshgrid((torch.arange(h,device=z.device)+.5)/h,
                           (torch.arange(w,device=z.device)+.5)/w,indexing='ij')
        flags=internal.float()[:,:,None,None].expand(-1,-1,h,w)
        distances=torch.where(flags.bool(),torch.stack([x,1-x,y,1-y]),1.)
        inputs=torch.cat([z,guide,distances,flags],1).to(z.dtype)
        scores=self.visibility(inputs)
        r=scores.float().sigmoid().detach()
        if self.mode=='K1':r=(distances*100).clamp_max(1)
        if self.mode in ('H10','H00'):r=torch.ones_like(r)
        if self.mode in ('H00','H01'):
            edges=(z-F.avg_pool2d(z,3,1,1,count_include_pad=False))[:,None].expand(-1,4,-1,-1,-1)
        else:
            edges=directional(z)
        delta=self.project((edges*r[:,:,None].to(z.dtype)).flatten(1,2))
        return self.beta*(0.5+q)*delta,scores


class Detector(nn.Module):
    def __init__(self, mode, pretrained=None):
        super().__init__()
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode
        base=make_base()
        if pretrained is not None:load_shared(base,pretrained)
        self.backbone,self.encoder,self.decoder=base.backbone,base.encoder,base.decoder
        self.router=DetailRouter(mode if mode.startswith('G') else 'G3o')
        self.edge=None if mode.startswith('G') else EdgeBlock(mode)

    def forward(self,x,internal,targets=None):
        hw=x.shape[-2:]
        enc=self.encoder(self.backbone(x),targets,*hw)
        feats=enc['feats']
        out,scale=self.router(feats)
        scores=None
        if self.edge is not None:
            guide=F.interpolate(self.router.guide(feats[-1]),size=feats[0].shape[-2:],
                                mode='bilinear',align_corners=False).tanh()
            q=scale.detach().softmax(1)[:,1:2]
            delta,scores=self.edge(feats[0],guide,q,internal)
            out[0]=out[0]+delta
        enc['feats']=out
        pred=self.decoder(enc,targets,None)
        aux={}
        if self.training and scale is not None:
            labels=center_labels(scale,targets,hw,self.mode in ('G3v','H11v'))
            pairs=range(0,len(targets),2)
            aux['scale']=sum(scale_loss(scale[i:i+2],labels[i:i+2]) for i in pairs)/len(pairs)
            if scores is not None:
                aux['edge']=sum(visibility_loss(scores[i:i+2],targets[i:i+2],labels[i:i+2])
                                for i in pairs)/len(pairs)
        return pred,aux,scores
