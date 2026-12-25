"""Development-only depth ablation."""
import json
import math
import unittest
from .training_rotary_language import RotaryLanguageModel, TRAIN, MATCHED, LONG, evaluate

SEEDS=(101,202,303)
STEPS=240

def accepted(r):
    return r["matched"]["accuracy"]>=.75 and r["long"]["accuracy"]==1 and all(r[k]["loss"]<math.log(4) for k in ("matched","long"))

def run():
    results=[]
    for seed in SEEDS:
        for depth in (1,2):
            m=RotaryLanguageModel(vocab=4,d=4,context=8,layers=depth,seed=seed)
            for i in range(STEPS):
                m.train_step(TRAIN[i%len(TRAIN)])
            r={"seed":seed,"depth":depth,"parameters":len(m.params),"matched":evaluate(m,MATCHED),"long":evaluate(m,LONG)}
            r["passed"]=accepted(r)
            results.append(r)
    return {"partition":"development","runs":results,"depth_gate":{str(d):all(r["passed"] for r in results if r["depth"]==d) for d in (1,2)},"production_accepted":False}

class DepthTests(unittest.TestCase):
    def test_counts(self):
        a,b=[RotaryLanguageModel(vocab=4,d=4,layers=d) for d in (1,2)]
        self.assertEqual((len(a.params),len(b.params)),(288,532))
    def test_shared_initialization(self):
        a,b=[RotaryLanguageModel(vocab=4,d=4,layers=d) for d in (1,2)]
        self.assertEqual([p.data for p in a.blocks[0].parameters()],[p.data for p in b.blocks[0].parameters()])
    def test_gate(self):
        r={"matched":{"accuracy":.75,"loss":.5},"long":{"accuracy":1,"loss":.5}}
        self.assertTrue(accepted(r))
        r["long"]["accuracy"]=.5
        self.assertFalse(accepted(r))
    def test_deep_update(self):
        m=RotaryLanguageModel(vocab=4,d=4,layers=2)
        p=m.blocks[1].parameters()
        before=[v.data for v in p]
        self.assertTrue(math.isfinite(m.train_step(TRAIN[0])))
        self.assertNotEqual(before,[v.data for v in p])

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
