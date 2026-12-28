"""Score observable language development separately from exact correctness."""
import argparse
import ast
import json
import re
import unittest

def measure(answer):
    words = re.findall(r"[А-Яа-яЁё]+", answer.casefold())
    letters = "".join(words)
    run = bool(re.search(r"(.)\1{3,}", letters))
    repeated = len(words) >= 3 and len(set(words)) == 1
    return dict(empty=not answer.strip(), russian_words=len(words),
                multiword=len(words)>=2, repeated=run or repeated,
                letter_only=bool(words) and all(len(w)==1 for w in words))

def summarize(rows):
    if not rows:
        raise ValueError("No exam rows")
    scores=[measure(r["generated"]) for r in rows]
    return dict(total=len(rows), exact=sum(r["exact"] for r in rows),
                eos=sum(r["eos"] for r in rows),
                **{k:sum(s[k] for s in scores) for k in scores[0]})

def read_log(path):
    pattern=re.compile(r'EXAM question=("(?:\\.|[^"\\])*") generated=("(?:\\.|[^"\\])*") expected=("(?:\\.|[^"\\])*") exact=(true|false) status=(.*)$')
    rows=[]
    with open(path,encoding="utf-8") as f:
        for line in f:
            m=pattern.search(line)
            if m:
                q,a,e=map(ast.literal_eval,m.groups()[:3])
                rows.append(dict(question=q,generated=a,expected=e,exact=m[4]=="true",eos=m[5].strip()=="Ok(Eos)"))
    return rows

class Tests(unittest.TestCase):
    def test_stutter(self):
        self.assertTrue(measure("и и и и")["repeated"])
        self.assertTrue(measure("аааааа")["repeated"])
        self.assertTrue(measure("и а и")["letter_only"])
    def test_phrase(self):
        m=measure("Я программа.")
        self.assertTrue(m["multiword"])
        self.assertFalse(m["repeated"])
        self.assertFalse(m["letter_only"])
    def test_empty(self):
        self.assertTrue(measure(" ")["empty"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("log",nargs="?")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        unittest.main(argv=["metrics"])
    elif a.log:
        print(json.dumps(summarize(read_log(a.log)),ensure_ascii=False))
    else:
        p.error("provide a log or --self-test")
