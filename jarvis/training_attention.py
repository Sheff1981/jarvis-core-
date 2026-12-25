"""Reference causal attention, bounded scalar autodiff."""
import math
import unittest
from .training_autograd import Value
from .training_tensor import Tensor

def exp_value(x):
    y=math.exp(x.data)
    return Value(y,((x,y),))

def reciprocal(x):
    y=1/x.data
    return Value(y,((x,-y*y),))

def attention(q,k,v,heads=1):
    if q.shape!=k.shape or q.shape!=v.shape:
        raise ValueError("Shape mismatch")
    n,d=q.shape
    if type(heads) is not int or heads<1 or d%heads or n>32 or d>64:
        raise ValueError("Reference attention budget")
    width=d//heads
    out=[]
    for i in range(n):
        row=[]
        for h in range(heads):
            a=h*width
            b=a+width
            scores=[sum(q.rows[i][t]*k.rows[j][t] for t in range(a,b))*(1/math.sqrt(width)) for j in range(i+1)]
            peak=max(s.data for s in scores)
            ex=[exp_value(s-peak) for s in scores]
            inv=reciprocal(sum(ex))
            probs=[e*inv for e in ex]
            row.extend(sum(p*v.rows[j][t] for j,p in enumerate(probs)) for t in range(a,b))
        out.append(row)
    return Tensor(out)

class AttentionTests(unittest.TestCase):
    def test_uniform(self):
        z=Tensor([[0,0],[0,0]])
        v=Tensor([[2,4],[6,8]])
        self.assertEqual(attention(z,z,v,2).values(),[[2,4],[4,6]])
    def test_causal(self):
        q=Tensor([[1],[2]])
        k=Tensor([[3],[4]])
        v=Tensor([[5],[6]])
        y=attention(q,k,v)
        y.rows[0][0].backward()
        self.assertEqual(v.rows[0][0].grad,1)
        self.assertEqual(v.rows[1][0].grad,0)
    def test_gradient(self):
        def run(x):
            q=Tensor([[0],[x]])
            y=attention(q,Tensor([[0],[1]]),Tensor([[0],[2]]))
            return q,y.rows[1][0]
        q,y=run(0.3)
        y.backward()
        h=1e-6
        self.assertAlmostEqual(q.rows[1][0].grad,(run(0.3+h)[1].data-run(0.3-h)[1].data)/(2*h),places=6)
    def test_invalid(self):
        z=Tensor([[0,0]])
        with self.assertRaises(ValueError):
            attention(z,z,z,3)

if __name__=="__main__":
    unittest.main()
