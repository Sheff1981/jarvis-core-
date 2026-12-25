"""Rotary language model and controlled development comparison."""
import json
import math
import unittest
from .training_position import PositionFreeModel, VARIANTS, shared_parameters
from .training_rope import RotaryBlock
from .training_optimizer import AdamW

class RotaryLanguageModel(PositionFreeModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        seed=kwargs.get("seed",42)
        d=len(self.tokens[0])
        self.blocks=[RotaryBlock(d,b.heads,seed+i) for i,b in enumerate(self.blocks)]
        self.params=[p for row in self.tokens for p in row]+[p for b in self.blocks for p in b.parameters()]+self.norm.parameters()+self.head.parameters()
        self.optimizer=AdamW(len(self.params),lr=0.01,decay=0)

# All prefixes and both lengths are represented during training.
TRAIN=((3,0,1,2,0),(3,1,0,2,1),(2,0,1,3,0),(2,1,0,3,1),
       (2,2,0,1,3,0),(2,2,1,0,3,1))
MATCHED=((2,0,1,2,0),(2,1,0,2,1),(3,0,1,3,0),(3,1,0,3,1))
LONG=((3,3,3,0,1,2,0),(3,3,3,1,0,2,1))

def evaluate(m,rows):
    correct=0
    loss=0
    for s in rows:
        row=m.logits(s[:-1]).values()[-1]
        peak=max(row)
        loss+=peak+math.log(sum(math.exp(x-peak) for x in row))-row[s[-1]]
        correct+=max(range(len(row)),key=row.__getitem__)==s[-1]
    return {"accuracy":correct/len(rows),"loss":loss/len(rows),"targets":len(rows)}

def run():
    results=[]
    for seed in (42,43,44):
        models=[cls(vocab=4,d=4,context=8,layers=1,seed=seed) for cls in (*VARIANTS,RotaryLanguageModel)]
        ref=[p.data for p in shared_parameters(models[0])]
        assert all([p.data for p in shared_parameters(m)]==ref for m in models)
        for m in models:
            for i in range(240):
                m.train_step(TRAIN[i%len(TRAIN)])
            results.append({"seed":seed,"variant":type(m).__name__,"matched":evaluate(m,MATCHED),"long":evaluate(m,LONG)})
    return {"partition":"development","runs":results,"production_accepted":False}

class RotaryLanguageTests(unittest.TestCase):
    def test_initialization(self):
        a=PositionFreeModel(vocab=4,layers=1)
        b=RotaryLanguageModel(vocab=4,layers=1)
        self.assertEqual([p.data for p in a.params],[p.data for p in b.params])
    def test_update(self):
        m=RotaryLanguageModel(vocab=4,layers=1)
        before=[p.data for p in m.params]
        self.assertTrue(math.isfinite(m.train_step(TRAIN[0])))
        self.assertNotEqual(before,[p.data for p in m.params])
    def test_partitions(self):
        self.assertFalse(set(TRAIN)&set(MATCHED+LONG))
        for rows in (MATCHED,LONG):
            for a,b in zip(rows[::2],rows[1::2]):
                self.assertEqual(sorted(a[:-1]),sorted(b[:-1]))
                self.assertNotEqual(a[-1],b[-1])

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
