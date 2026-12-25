"""Bounded pre-norm causal transformer reference."""
import random
import unittest
from .training_autograd import Value
from .training_tensor import Tensor
from .training_layers import Dense
from .training_attention import attention

class LayerNorm:
    def __init__(self,d):
        self.d=d
        self.scale=[Value(1) for _ in range(d)]
        self.bias=[Value(0) for _ in range(d)]
    def parameters(self):
        return self.scale+self.bias
    def __call__(self,x):
        if x.shape[1]!=self.d:
            raise ValueError("Width mismatch")
        rows=[]
        for r in x.rows:
            mean=sum(r)*(1/self.d)
            c=[v-mean for v in r]
            var=sum(v*v for v in c)*(1/self.d)+1e-5
            inv=Value(var.data**-0.5,((var,-0.5*var.data**-1.5),))
            rows.append([v*inv*s+b for v,s,b in zip(c,self.scale,self.bias)])
        return Tensor(rows)

class TransformerBlock:
    def __init__(self,d=8,heads=2,seed=42):
        if type(d) is not int or type(heads) is not int or not 1<=d<=16 or heads<1 or d%heads:
            raise ValueError("Reference dimensions")
        self.d,self.heads=d,heads
        rng=random.Random(seed)
        self.n1,self.n2=LayerNorm(d),LayerNorm(d)
        self.q,self.k,self.v,self.o=[Dense(d,d,rng) for _ in range(4)]
        self.up,self.down=Dense(d,4*d,rng),Dense(4*d,d,rng)
    def parameters(self):
        return [p for layer in (self.n1,self.n2,self.q,self.k,self.v,self.o,self.up,self.down) for p in layer.parameters()]
    def __call__(self,x):
        if x.shape[1]!=self.d or x.shape[0]>32:
            raise ValueError("Reference input dimensions")
        z=self.n1(x)
        y=x+self.o(attention(self.q(z),self.k(z),self.v(z),self.heads))
        return y+self.down(self.up(self.n2(y)).tanh())

class BlockTests(unittest.TestCase):
    def test_shape(self):
        b=TransformerBlock(4,2)
        self.assertEqual(b(Tensor([[1,2,3,4]])).shape,(1,4))
    def test_causal(self):
        b=TransformerBlock(4,2)
        a=b(Tensor([[1,2,3,4],[0,0,0,0]])).values()
        c=b(Tensor([[1,2,3,4],[9,8,7,6]])).values()
        self.assertEqual(a[0],c[0])
    def test_norm(self):
        n=LayerNorm(2)
        self.assertEqual(n(Tensor([[3,3]])).values(),[[0,0]])
    def test_gradient(self):
        b=TransformerBlock(4,2)
        x=Tensor([[1,2,3,4],[4,2,1,3]])
        b(x).sum().backward()
        p=b.up.weights.rows[0][0]
        g=p.grad
        w=p.data
        h=1e-6
        p.data=w+h
        a=b(x).sum().data
        p.data=w-h
        c=b(x).sum().data
        p.data=w
        self.assertAlmostEqual(g,(a-c)/(2*h),places=5)
    def test_count(self):
        self.assertEqual(len(TransformerBlock(4,2).parameters()),244)

if __name__=="__main__":
    unittest.main()
