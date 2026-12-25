"""Order-sensitive development benchmark with balanced paired targets."""
import json
import math
import unittest
from .training_position import VARIANTS

TRAIN=tuple((a,b,2,a) for a,b in ((0,1),(1,0)))
TEST=tuple((3,a,b,2,a) for a,b in ((0,1),(1,0)))+tuple((3,3,a,b,2,a) for a,b in ((0,1),(1,0)))

def evaluate(m):
    correct=0
    loss=0.0
    for s in TEST:
        row=m.logits(s[:-1]).values()[-1]
        peak=max(row)
        loss+=peak+math.log(sum(math.exp(x-peak) for x in row))-row[s[-1]]
        correct+=max(range(len(row)),key=row.__getitem__)==s[-1]
    return {"accuracy":correct/len(TEST),"loss":loss/len(TEST),"targets":len(TEST)}

def run():
    results=[]
    for seed in (42,43,44):
        for cls in VARIANTS:
            m=cls(vocab=4,d=4,context=8,layers=1,seed=seed)
            before=evaluate(m)
            for i in range(160):
                m.train_step(TRAIN[i%len(TRAIN)])
            results.append({"seed":seed,"variant":cls.__name__,"before":before,"after":evaluate(m)})
    return {"partition":"development","order_blind_accuracy_ceiling":0.5,"runs":results,"production_accepted":False}

class OrderTests(unittest.TestCase):
    def test_pairs(self):
        for a,b in zip(TEST[::2],TEST[1::2]):
            self.assertEqual(sorted(a[:-1]),sorted(b[:-1]))
            self.assertEqual(a[-2],b[-2])
            self.assertNotEqual(a[-1],b[-1])
    def test_disjoint(self):
        self.assertFalse(set(TRAIN)&set(TEST))
    def test_metrics(self):
        m=VARIANTS[0](vocab=4,layers=1)
        r=evaluate(m)
        self.assertEqual(r["targets"],4)
        self.assertTrue(math.isfinite(r["loss"]))
        self.assertTrue(0<=r["accuracy"]<=1)

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
