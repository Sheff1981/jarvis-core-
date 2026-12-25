"""Civilian mathematical curriculum; deterministic synthetic data, no model dependency."""
import hashlib
import json
from random import Random
from fractions import Fraction

VERSION = 1

def generate(count=300, seed=20261225):
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("count must be 1..10000")
    if type(seed) is not int:
        raise ValueError("integer seed required")
    rng = Random(seed)
    seen = set()
    rows = []
    while len(rows) < count:
        a, b = rng.randint(-999,999), rng.randint(1,999)
        kind = rng.choice(("fraction","linear","polynomial","derivative","rectangle"))
        if kind == "fraction":
            question = f"Reduce the fraction {a}/{b}."
            answer = str(Fraction(a,b))
        elif kind == "linear":
            question = f"Solve {b}x + ({a}) = 0."
            answer = str(Fraction(-a,b))
        elif kind == "polynomial":
            x = rng.randint(-20,20)
            question = f"Evaluate {a} + {b}x^2 at x={x}."
            answer = str(a+b*x*x)
        elif kind == "derivative":
            n = rng.randint(2,12)
            question = f"Differentiate {b}x^{n} + ({a})."
            answer = f"{b*n}x^{n-1}"
        else:
            w = abs(a)+1
            question = f"Find the area of a rectangle with sides {w} and {b}."
            answer = str(w*b)
        key = hashlib.sha256(question.encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        bucket = int(key[:8],16)%100
        split = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
        rows.append(dict(id=key,topic=kind,prompt=question,answer=answer,split=split,source="synthetic-math-v1"))
    return rows

def jsonl(count=300, seed=20261225):
    return "".join(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n" for row in generate(count,seed))
