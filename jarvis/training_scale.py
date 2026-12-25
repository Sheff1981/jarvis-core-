"""Reference scaling probe; not a production training engine."""
import json
import math
import time
import tracemalloc
import unittest
from .training_rotary_language import RotaryLanguageModel, TRAIN, MATCHED, LONG, evaluate

def parameter_count(vocab,d,layers):
    return 2*vocab*d+vocab+2*d+layers*(12*d*d+13*d)

def probe(d,layers,steps=60):
    if d not in (4,8,16) or layers not in (1,2,4) or not 1<=steps<=240:
        raise ValueError("Reference budget")
    tracemalloc.start()
    start=time.perf_counter()
    try:
        m=RotaryLanguageModel(vocab=4,d=d,context=8,layers=layers,seed=101)
        assert len(m.params)==parameter_count(4,d,layers)
        s=TRAIN[0]
        initial=m.loss(s[:-1],s[1:]).data
        for i in range(steps):
            m.train_step(TRAIN[i%len(TRAIN)])
        final=m.loss(s[:-1],s[1:]).data
        result={"width":d,"layers":layers,"parameters":len(m.params),"initial_loss":initial,"final_loss":final,"matched":evaluate(m,MATCHED),"long":evaluate(m,LONG)}
        result["elapsed_seconds"]=time.perf_counter()-start
        result["python_peak_bytes"]=tracemalloc.get_traced_memory()[1]
        return result
    finally:
        tracemalloc.stop()

class ScaleTests(unittest.TestCase):
    def test_counts(self):
        for d in (4,8,16):
            for l in (1,2,4):
                self.assertEqual(len(RotaryLanguageModel(vocab=4,d=d,layers=l).params),parameter_count(4,d,l))
    def test_budget(self):
        with self.assertRaises(ValueError):
            probe(32,2)
    def test_probe(self):
        r=probe(4,1,1)
        self.assertTrue(math.isfinite(r["final_loss"]))
        self.assertGreater(r["python_peak_bytes"],0)

if __name__=="__main__":
    print(json.dumps({"partition":"development","runs":[probe(d,l) for d,l in ((4,2),(8,2),(16,2),(16,4))],"production_accepted":False},allow_nan=False))
