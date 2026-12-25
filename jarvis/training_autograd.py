"""Scalar reverse-mode reference, not a production tensor engine."""
import math
import unittest
from .training_optimizer import AdamW

class Value:
    def __init__(self, data, parents=()):
        self.data=float(data)
        if not math.isfinite(self.data):
            raise ValueError("Nonfinite value")
        self.parents=parents
        self.grad=0.0

    @staticmethod
    def coerce(x):
        return x if isinstance(x, Value) else Value(x)

    def __add__(self, other):
        b=self.coerce(other)
        return Value(self.data+b.data, ((self,1.0),(b,1.0)))
    __radd__=__add__

    def __mul__(self, other):
        b=self.coerce(other)
        return Value(self.data*b.data, ((self,b.data),(b,self.data)))
    __rmul__=__mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-self.coerce(other))

    def tanh(self):
        y=math.tanh(self.data)
        return Value(y, ((self,1-y*y),))

    def backward(self):
        order=[]
        seen=set()
        stack=[(self,False)]
        while stack:
            node,done=stack.pop()
            if done:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node,True))
                stack.extend((p,False) for p,_ in node.parents)
        grads={self:1.0}
        for node in reversed(order):
            g=grads.get(node,0.0)
            for p,d in node.parents:
                grads[p]=grads.get(p,0.0)+g*d
        if not all(math.isfinite(g) for g in grads.values()):
            raise ValueError("Nonfinite gradient")
        for node in order:
            node.grad=grads.get(node,0.0)

class GradientTests(unittest.TestCase):
    def test_shared(self):
        x=Value(3)
        y=x*x+x
        y.backward()
        self.assertEqual(x.grad,7)
        y.backward()
        self.assertEqual(x.grad,7)
    def test_chain(self):
        x=Value(0.3)
        y=(x*2).tanh()
        y.backward()
        self.assertAlmostEqual(x.grad,2*(1-math.tanh(0.6)**2))
    def test_finite_difference(self):
        x=Value(0.7)
        y=(x*x+x).tanh()
        y.backward()
        f=lambda t: math.tanh(t*t+t)
        h=1e-6
        self.assertAlmostEqual(x.grad,(f(0.7+h)-f(0.7-h))/(2*h),places=6)
    def test_optimizer(self):
        opt=AdamW(1,lr=0.05,decay=0)
        w=0.0
        for _ in range(300):
            x=Value(w)
            e=x*2-6
            loss=e*e
            loss.backward()
            w=opt.step([w],[x.grad])[0]
        self.assertAlmostEqual(w,3,places=3)

if __name__=="__main__":
    unittest.main()
