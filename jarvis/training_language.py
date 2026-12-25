"""Tiny autoregressive reference model, not production weights."""
import math
import random
import unittest
from .training_autograd import Value
from .training_tensor import Tensor
from .training_layers import Dense
from .training_transformer import TransformerBlock, LayerNorm
from .training_attention import exp_value
from .training_optimizer import AdamW

class LanguageModel:
    def __init__(self,vocab=8,d=4,context=8,layers=2,seed=42):
        if not (2<=vocab<=64 and 2<=d<=16 and 1<=context<=32 and 1<=layers<=4):
            raise ValueError("Reference budget")
        rng=random.Random(seed)
        self.vocab,self.context=vocab,context
        self.tokens=[[Value(rng.uniform(-0.2,0.2)) for _ in range(d)] for _ in range(vocab)]
        self.positions=[[Value(rng.uniform(-0.2,0.2)) for _ in range(d)] for _ in range(context)]
        self.blocks=[TransformerBlock(d,2 if d%2==0 else 1,seed+i) for i in range(layers)]
        self.norm=LayerNorm(d)
        self.head=Dense(d,vocab,rng)
        self.params=[p for table in (self.tokens,self.positions) for row in table for p in row]+[p for b in self.blocks for p in b.parameters()]+self.norm.parameters()+self.head.parameters()
        self.optimizer=AdamW(len(self.params),lr=0.01,decay=0)
    def logits(self,ids):
        if not 1<=len(ids)<=self.context or any(type(i) is not int or not 0<=i<self.vocab for i in ids):
            raise ValueError("Invalid tokens")
        x=Tensor([[a+b for a,b in zip(self.tokens[t],self.positions[i])] for i,t in enumerate(ids)])
        for b in self.blocks:
            x=b(x)
        return self.head(self.norm(x))
    def loss(self,ids,targets):
        if len(ids)!=len(targets) or any(type(t) is not int or not 0<=t<self.vocab for t in targets):
            raise ValueError("Invalid targets")
        losses=[]
        for row,t in zip(self.logits(ids).rows,targets):
            peak=max(v.data for v in row)
            z=sum(exp_value(v-peak) for v in row)
            logz=Value(math.log(z.data),((z,1/z.data),))
            losses.append(logz+peak-row[t])
        return sum(losses)*(1/len(losses))
    def train_step(self,sequence):
        loss=self.loss(sequence[:-1],sequence[1:])
        for p in self.params:
            p.grad=0.0
        loss.backward()
        weights=self.optimizer.step([p.data for p in self.params],[p.grad for p in self.params])
        for p,w in zip(self.params,weights):
            p.data=w
        return loss.data
    def next_token(self,ids):
        row=self.logits(ids).rows[-1]
        return max(range(self.vocab),key=lambda i:row[i].data)

class LanguageTests(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(LanguageModel().logits([1,2]).shape,(2,8))
    def test_causal(self):
        m=LanguageModel()
        self.assertEqual(m.logits([1,2]).values()[0],m.logits([1,3]).values()[0])
    def test_invalid(self):
        with self.assertRaises(ValueError):
            LanguageModel().logits([8])
    def test_learning(self):
        m=LanguageModel(vocab=4,layers=1)
        seq=[0,1,2,3]
        initial=m.loss(seq[:-1],seq[1:]).data
        for _ in range(60):
            m.train_step(seq)
        self.assertLess(m.loss(seq[:-1],seq[1:]).data,initial*0.5)
    def test_next(self):
        self.assertIn(LanguageModel().next_token([1]),range(8))

if __name__=="__main__":
    unittest.main()
