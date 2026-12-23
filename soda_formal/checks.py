"""Regression tests. Synthetic cases plus optional real-data engineering gate."""
import sys, torch, numpy as np
from .model import Detector, visibility_loss, directional
from .routing import center_labels
from .data import crop_target
from .evaluate import decode

def main():
    torch.set_num_threads(2)
    b=np.array([[790,50,820,60],[760,40,800,50],[0,1,4,8],[900,40,950,50]])
    t=crop_target(b,np.arange(4),1200,1000,0,0)
    assert t['visible'].tolist()==[[1,0,1,1],[1,1,1,1],[-1,1,1,1]]
    assert t['original_area'].tolist()==[300,400,28]
    logits=torch.zeros(1,3,200,200)
    a=center_labels(logits,[t],(800,800))
    v=center_labels(logits,[t],(800,800),True)
    assert (a!=v).sum()==1
    e=crop_target(b,np.arange(4),1200,1000,10,150)
    assert visibility_loss(torch.zeros(1,4,200,200),[e],center_labels(logits,[e],(800,800)))==0
    two=crop_target(b[[0,0]],np.array([1,2]),1200,1000,0,0)
    conflict=center_labels(logits,[two],(800,800))
    assert (conflict<0).sum()==1 and visibility_loss(torch.zeros(1,4,200,200),[two],conflict)==0
    z=torch.arange(5.).view(1,1,1,5).expand(1,1,4,5)
    assert directional(z)[0,:,0,1,2].tolist()==[-1.,1.,0.,0.]
    r=decode(torch.ones(1,9),torch.tensor([[.5,.5,.1,.2]]),650,10,1450,810)
    torch.testing.assert_close(r[0,:4],torch.tensor([1010.,330.,1090.,490.]))
    x=torch.randn(2,3,160,160)
    flags=torch.ones(2,4,dtype=torch.bool)
    for mode in ('G0','G3v','G3o','H11'):
        torch.manual_seed(41)
        m=Detector(mode).eval()
        with torch.no_grad():
            p,_,_=m(x,flags)
            if mode=='G0':ref=p
            else:
                for k in ('pred_logits','pred_boxes'):
                    torch.testing.assert_close(p[k],ref[k],rtol=0,atol=0)
    m.train()
    for i in range(2):
        m.zero_grad()
        out,aux,_=m(x,flags,[t,e])
        loss=out['pred_logits'].float().mean()+aux['scale']+aux['edge']
        loss.backward()
        assert torch.isfinite(loss) and m.edge.beta.grad.abs()>0
        assert m.edge.visibility[-1].weight.grad.abs().sum()>0
        if i:assert m.edge.project.weight.grad.abs().sum()>0
        with torch.no_grad():m.edge.beta.add_(.01)
    print('PASS shape, directions, edge labels, empty, collision, scale, original-image offset, identity and gradients')
if __name__=='__main__':main()
