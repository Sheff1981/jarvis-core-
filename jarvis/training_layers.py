"""Small CPU reference network, independent of production model weights."""
import random
import math
import unittest
from .training_tensor import Tensor
from .training_autograd import Value
from .training_optimizer import AdamW

class Dense:
    def __init__(self, inputs, outputs, rng):
        if not (1 <= inputs <= 64 and 1 <= outputs <= 64):
            raise ValueError("Reference layer dimensions")
        bound=math.sqrt(6/(inputs+outputs))
        self.weights=Tensor([[rng.uniform(-bound,bound) for _ in range(outputs)] for _ in range(inputs)])
        self.bias=Tensor([[0.0]*outputs])
    def parameters(self):
        return [v for r in self.weights.rows for v in r]+list(self.bias.rows[0])
    def __call__(self, x):
        y=x.matmul(self.weights)
        return Tensor([[v+b for v,b in zip(r,self.bias.rows[0])] for r in y.rows])

def mse(pred, target):
    if pred.shape!=target.shape:
        raise ValueError("Target shape mismatch")
    errors=[a-b for r,s in zip(pred.rows,target.rows) for a,b in zip(r,s)]
    return sum(e*e for e in errors)*(1/len(errors))

class Network:
    def __init__(self, seed=42):
        rng=random.Random(seed)
        self.hidden=Dense(2,8,rng)
        self.output=Dense(8,1,rng)
        self.params=self.hidden.parameters()+self.output.parameters()
        self.optimizer=AdamW(len(self.params),lr=0.03,decay=0)
    def predict(self,x):
        return self.output(self.hidden(x).tanh())
    def train_step(self,x,y):
        loss=mse(self.predict(x),y)
        loss.backward()
        updated=self.optimizer.step([p.data for p in self.params],[p.grad for p in self.params])
        for p,w in zip(self.params,updated):
            p.data=w
        return loss.data

class LayerTests(unittest.TestCase):
    def test_bias(self):
        d=Dense(2,1,random.Random(1))
        d(Tensor([[0,0],[0,0]])).sum().backward()
        self.assertEqual(d.bias.gradients(),[[2]])
    def test_loss(self):
        self.assertEqual(mse(Tensor([[1],[3]]),Tensor([[0],[1]])).data,2.5)
    def test_seed(self):
        self.assertEqual([p.data for p in Network().params],[p.data for p in Network().params])
    def test_xor(self):
        n=Network()
        x=Tensor([[0,0],[0,1],[1,0],[1,1]])
        y=Tensor([[0],[1],[1],[0]])
        for _ in range(500):
            n.train_step(x,y)
        self.assertLess(mse(n.predict(x),y).data,0.01)

if __name__=="__main__":
    unittest.main()
