"""CPU reference AdamW for small experiments, not a tensor backend."""
import math
import unittest

class AdamW:
    def __init__(self, size, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, decay=0.01):
        if type(size) is not int or not 1 <= size <= 100000:
            raise ValueError("Invalid reference size")
        if not all(math.isfinite(x) for x in (lr,beta1,beta2,eps,decay)) or not (lr>0 and eps>0 and decay>=0 and 0<=beta1<1 and 0<=beta2<1):
            raise ValueError("Invalid hyperparameters")
        self.size=size
        self.lr,self.b1,self.b2,self.eps,self.decay=lr,beta1,beta2,eps,decay
        self.m=[0.0]*size
        self.v=[0.0]*size
        self.t=0

    def step(self, weights, gradients):
        if len(weights)!=self.size or len(gradients)!=self.size:
            raise ValueError("Shape mismatch")
        if not all(math.isfinite(x) for seq in (weights,gradients) for x in seq):
            raise ValueError("Nonfinite input")
        t=self.t+1
        m=[self.b1*a+(1-self.b1)*g for a,g in zip(self.m,gradients)]
        v=[self.b2*a+(1-self.b2)*g*g for a,g in zip(self.v,gradients)]
        out=[w-self.lr*(a/(1-self.b1**t)/(math.sqrt(b/(1-self.b2**t))+self.eps)+self.decay*w) for w,a,b in zip(weights,m,v)]
        if not all(math.isfinite(x) for seq in (m,v,out) for x in seq):
            raise ValueError("Nonfinite update")
        self.m,self.v,self.t=m,v,t
        return out

class OptimizerTests(unittest.TestCase):
    def test_reference(self):
        opt=AdamW(1,lr=0.1,decay=0)
        self.assertAlmostEqual(opt.step([1.0],[2.0])[0],0.9,places=7)
    def test_convergence(self):
        opt=AdamW(1,lr=0.05,decay=0)
        w=[3.0]
        for _ in range(300):
            w=opt.step(w,[2*w[0]])
        self.assertLess(abs(w[0]),0.001)
    def test_reject(self):
        opt=AdamW(1)
        with self.assertRaises(ValueError):
            opt.step([1.0],[float("nan")])
        self.assertEqual(opt.t,0)
    def test_shape(self):
        with self.assertRaises(ValueError):
            AdamW(2).step([1.0],[1.0])

if __name__=="__main__":
    unittest.main()
