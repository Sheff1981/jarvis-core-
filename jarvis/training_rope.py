"""Bounded differentiable rotary position encoding."""
import math
import unittest
from .training_tensor import Tensor
from .training_attention import attention
from .training_transformer import TransformerBlock

def rotate(x, heads, offset=0):
    n,d=x.shape
    if type(heads) is not int or heads<1 or d%(2*heads) or type(offset) is not int or not 0<=offset<=1000000:
        raise ValueError("Invalid rotary dimensions or offset")
    w=d//heads
    rows=[]
    for i,r in enumerate(x.rows):
        out=[]
        for h in range(heads):
            for j in range(0,w,2):
                a,b=r[h*w+j:h*w+j+2]
                angle=(i+offset)/10000**(j/w)
                c,s=math.cos(angle),math.sin(angle)
                out.extend((a*c-b*s,a*s+b*c))
        rows.append(out)
    return Tensor(rows)

def rotary_attention(q,k,v,heads=1,offset=0):
    return attention(rotate(q,heads,offset),rotate(k,heads,offset),v,heads)

class RotaryBlock(TransformerBlock):
    def __init__(self,d=8,heads=2,seed=42):
        super().__init__(d,heads,seed)
        if d%(2*heads):
            raise ValueError("Even rotary head width required")
    def __call__(self,x):
        if x.shape[1]!=self.d or x.shape[0]>32:
            raise ValueError("Reference input dimensions")
        z=self.n1(x)
        y=x+self.o(rotary_attention(self.q(z),self.k(z),self.v(z),self.heads))
        return y+self.down(self.up(self.n2(y)).tanh())

class RotaryTests(unittest.TestCase):
    def test_norm(self):
        x=Tensor([[1,2,3,4],[5,6,7,8]])
        for a,b in zip(x.values(),rotate(x,2,7).values()):
            self.assertAlmostEqual(sum(v*v for v in a),sum(v*v for v in b))
    def test_relative(self):
        x=Tensor([[1,2],[3,4]])
        a=rotate(x,1,0).values()
        b=rotate(x,1,11).values()
        self.assertAlmostEqual(sum(u*v for u,v in zip(*a)),sum(u*v for u,v in zip(*b)))
    def test_gradient(self):
        x=Tensor([[2,3]])
        rotate(x,1,1).sum().backward()
        self.assertAlmostEqual(x.rows[0][0].grad,math.cos(1)+math.sin(1))
    def test_causal(self):
        b=RotaryBlock(4,2)
        self.assertEqual(b(Tensor([[1,2,3,4],[0,0,0,0]])).values()[0],b(Tensor([[1,2,3,4],[4,3,2,1]])).values()[0])
    def test_invalid(self):
        with self.assertRaises(ValueError):
            rotate(Tensor([[1,2,3]]),1)
    def test_parameter_count(self):
        self.assertEqual(len(RotaryBlock(4,2).parameters()),244)

if __name__=="__main__":
    unittest.main()
