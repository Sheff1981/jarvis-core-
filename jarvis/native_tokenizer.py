"""Deterministic byte BPE, trained only on supplied text."""
from collections import Counter
import json

def merge(seq,pair,new):
    out=[]; i=0
    while i<len(seq):
        if i+1<len(seq) and (seq[i],seq[i+1])==pair:
            out.append(new); i+=2
        else: out.append(seq[i]); i+=1
    return out

class Tokenizer:
    def __init__(self, merges=()):
        self.merges = []
        self.vocab = {i: bytes([i]) for i in range(256)}
        seen = set()
        for i, pair in enumerate(merges, 256):
            if (i >= 65536 or type(pair) not in (tuple, list) or len(pair) != 2
                    or any(type(x) is not int or not 0 <= x < i for x in pair)
                    or tuple(pair) in seen):
                raise ValueError("Invalid BPE merge")
            a, b = pair
            if len(self.vocab[a]) + len(self.vocab[b]) > 4096:
                raise ValueError("Oversized BPE token")
            seen.add((a, b))
            self.merges.append((a, b))
            self.vocab[i] = self.vocab[a] + self.vocab[b]
    @classmethod
    def train(cls,texts,limit=4096):
        if not 256<=limit<=65536: raise ValueError('vocab limit')
        rows=[list(t.encode('utf-8')) for t in texts]; merges=[]
        while 256+len(merges)<limit:
            counts=Counter(p for row in rows for p in zip(row,row[1:]))
            if not counts: break
            pair=min(counts,key=lambda p:(-counts[p],p))
            if counts[pair]<2: break
            rows=[merge(r,pair,256+len(merges)) for r in rows]; merges.append(pair)
        return cls(merges)
    def encode(self,text):
        row=list(text.encode('utf-8'))
        for i,p in enumerate(self.merges,256): row=merge(row,p,i)
        return row
    def decode(self,ids): return b''.join(self.vocab[i] for i in ids).decode('utf-8')
    def dumps(self): return json.dumps(self.merges)
    @classmethod
    def loads(cls, s):
        if len(s) > 2_000_000:
            raise ValueError("Oversized BPE file")
        pairs = json.loads(s)
        if type(pairs) is not list:
            raise ValueError("Expected BPE merge list")
        return cls(pairs)
