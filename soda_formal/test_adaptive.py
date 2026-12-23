"""CPU regression for resource decisions, loss grouping and variable gradient accumulation."""
import unittest
from .adaptive import Controller,admissible,split_cpu,pair_view,START_FREE

class AdaptiveTests(unittest.TestCase):
    def test_stable(self):
        good=(START_FREE,35,'3')
        self.assertFalse(admissible([good]*5))
        self.assertTrue(admissible([good]*6))
        for bad in [(START_FREE-1,35,'3'),(20000,35,'4'),(15000,85,'3')]:
            self.assertFalse(admissible([good]*5+[bad]))
        self.assertFalse(admissible([(17000,65,'3')]*6))

    def test_changes(self):
        c=Controller()
        for _ in range(3):c.observe(15)
        self.assertEqual(c.pick(11,23000,True,15),2)
        self.assertEqual(c.pick(12,23000,True,15),4)
        for _ in range(3):c.observe(15)
        self.assertEqual(c.pick(24,23000,True,15),4)
        self.assertEqual(c.pick(25,23000,False,15),8)
        self.assertEqual(c.pick(26,18000,False,15),4)
        self.assertEqual(c.pick(27,12000,False,15),2)
        self.assertEqual(c.pick(28,11000,True,15),0)

    def test_slowdown(self):
        for util,ratio in [(95,1.),(15,1.12)]:
            c=Controller()
            c.current=4
            c.observe(util,ratio)
            self.assertEqual(c.pick(17,15000,True,util),2)
            c.observe(util,ratio)
            self.assertEqual(c.pick(18,15000,True,util),0)

    def test_cost(self):
        c=Controller()
        for _ in range(12):c.record(2.)
        for _ in range(3):c.observe(0)
        self.assertEqual(c.pick(12,15000,True,0),4)
        for _ in range(12):c.record(2.3)
        self.assertEqual(c.pick(24,15000,True,0),2)
        self.assertEqual(c.ceiling,2)

    def test_order_and_norm(self):
        import torch
        for micro in [2,4,8]:
            x=torch.arange(16,dtype=torch.float)
            w=torch.tensor(1.,requires_grad=True)
            seen=[]
            for a,_,_,meta in split_cpu((x,x,list(x),list(range(16))),micro):
                seen.extend(meta)
                p={'aux':[{'v':w*a}],'up':x[:micro]}
                loss=0.
                for i in range(0,micro,2):
                    q=pair_view(p,i,micro)
                    self.assertIs(q['up'],p['up'])
                    loss+=q['aux'][0]['v'].sum()/(1+meta[i])
                (loss/(micro//2)/(16//micro)).backward()
            self.assertEqual(seen,list(range(16)))
            self.assertAlmostEqual(w.grad.item(),sum((2*i+1)/(i+1) for i in range(0,16,2))/8,places=5)

    def test_h11(self):
        import torch,numpy as np
        from .guard import Guard
        from .data import crop_target
        from .train import Detector,criterion,optimize
        torch.set_num_threads(2)
        torch.manual_seed(41)
        model=Detector('H11').train()
        for m in model.modules():
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):m.eval()
        b=np.array([[790,50,820,60],[760,40,800,50]])
        t=crop_target(b,np.arange(2),1200,1000,0,0)
        e=crop_target(b,np.arange(2),1200,1000,10,150)
        x=torch.randint(0,256,(8,3,160,160),dtype=torch.uint8)
        flags=torch.ones(8,4,dtype=torch.bool)
        targets=[t,e,e,e,t,t,e,t]
        fn=criterion()
        for size in (2,4,8):
            model.zero_grad(set_to_none=True)
            val=0.
            for i in range(0,8,size):
                batch=(x[i:i+size],flags[i:i+size],targets[i:i+size],None)
                val+=optimize(model,None,fn,batch,'cpu',Guard(False),8//size)/(8//size)
            self.assertTrue(0<val<float('inf'))
            self.assertTrue(model.edge.beta.grad.abs()>0)
            if size==2:
                ref=val
                grad=model.edge.beta.grad.clone()
            else:
                self.assertAlmostEqual(val,ref,delta=0.001*ref)
                torch.testing.assert_close(model.edge.beta.grad,grad,rtol=.005,atol=1e-5)

if __name__=='__main__':unittest.main()
