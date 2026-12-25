"""Reference network checkpoint; trusted SHA required, no pickle."""
import hashlib
import json
import math
import unittest
from .training_layers import Network, Tensor

def dump(network):
    o=network.optimizer
    payload={"schema":1,"architecture":[2,8,1],"weights":[p.data for p in network.params],"m":o.m,"v":o.v,"step":o.t,"hyper":[o.lr,o.b1,o.b2,o.eps,o.decay]}
    raw=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return raw,hashlib.sha256(raw).hexdigest()

def restore(raw, expected_sha):
    if len(raw)>65536 or hashlib.sha256(raw).hexdigest()!=expected_sha:
        raise ValueError("Checkpoint integrity")
    d=json.loads(raw)
    n=Network()
    o=n.optimizer
    if d["schema"]!=1 or d["architecture"]!=[2,8,1] or d["hyper"]!=[o.lr,o.b1,o.b2,o.eps,o.decay]:
        raise ValueError("Checkpoint compatibility")
    if type(d["step"]) is not int or not 0<=d["step"]<=10**9:
        raise ValueError("Invalid step")
    for key in ("weights","m","v"):
        a=d[key]
        if not isinstance(a,list) or len(a)!=len(n.params) or not all(type(x) in (float,int) and math.isfinite(x) for x in a):
            raise ValueError("Invalid state")
    if any(x<0 for x in d["v"]):
        raise ValueError("Invalid variance")
    for p,w in zip(n.params,d["weights"]):
        p.data=w
    o.m,o.v,o.t=d["m"],d["v"],d["step"]
    return n

class CheckpointTests(unittest.TestCase):
    def test_resume(self):
        n=Network()
        x=Tensor([[0,1],[1,1]])
        y=Tensor([[1],[0]])
        for _ in range(10):
            n.train_step(x,y)
        r=restore(*dump(n))
        for _ in range(10):
            self.assertEqual(n.train_step(x,y),r.train_step(x,y))
        self.assertEqual(dump(n),dump(r))
    def test_tamper(self):
        raw,pin=dump(Network())
        with self.assertRaises(ValueError):
            restore(raw+b" ",pin)
    def test_invalid_variance(self):
        raw,_=dump(Network())
        d=json.loads(raw)
        d["v"][0]=-1
        raw=json.dumps(d).encode()
        with self.assertRaises(ValueError):
            restore(raw,hashlib.sha256(raw).hexdigest())
    def test_roundtrip(self):
        n=Network()
        self.assertEqual(dump(n),dump(restore(*dump(n))))

if __name__=="__main__":
    unittest.main()
