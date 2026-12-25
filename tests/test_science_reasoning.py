import json
from fractions import Fraction
from itertools import combinations
from statistics import median, mean
import unittest
from jarvis.science_concept_review import review, PREVIEW_SHA
from jarvis.science_curriculum import preview as v1
from jarvis.science_expansion import preview as v2
from jarvis.science_reasoning import CASES, preview, solve
from jarvis.science_review import canonical, sha


def oracle(group,p):
    if group=='linear-system':
        s,t=p; return list(next((x,y) for x in range(-50,51) for y in range(-50,51) if x+y==s and 2*x+y==t))
    if group=='mixture':
        m,c,n,d=p; amount=sum([Fraction(c,100)]*m+[Fraction(d,100)]*n); return [str(amount),str(amount*100/Fraction(m+n))]
    if group=='probability':
        r,b=p; pairs=list(combinations(range(r+b),2)); return str(Fraction(sum(i<r and j<r for i,j in pairs),len(pairs)))
    if group=='robust-statistics':
        *v,out=p; updated=sorted(v[:-1]+[out]); return [str(Fraction(mean(v))),str(Fraction(sum(updated),len(updated))),median(updated)]
    if group=='geometry-border':
        w,h,t=p; return sum(x<t or x>=w-t or y<t or y>=h-t for x in range(w) for y in range(h))
    if group=='graph-path':
        a,b,c,d,e=p; graph={'A': [('B',a),('C',c),('D',e)],'B':[('D',b)],'C':[('D',d)],'D':[]}
        def paths(node,route,cost):
            if node=='D': return [(cost,route)]
            return [r for dest,w in graph[node] for r in paths(dest,route+dest,cost+w)]
        cost,route=min(paths('A','A',0)); return [route,cost]
    if group=='task-schedule':
        a,b,c=p; return next(t for t in range(a+b+c+1) if t-c>=a and t-c>=b)
    if group=='modular':
        a,b,m=p; return [(pow(a,-1,m)*b)%m]
    if group=='matrix-vector':
        a,b,c,d,x,y=p; return [sum(i*j for i,j in zip(row,(x,y))) for row in ((a,b),(c,d))]
    if group=='kinematics':
        a,t,u=p; speeds=[a*i for i in range(t+1)]+[a*t]*u; return [speeds[-1],str(sum(Fraction(x+y,2) for x,y in zip(speeds,speeds[1:])))]
    if group=='ideal-circuit':
        a,b,c,v=p; r=1/(Fraction(1,a)+Fraction(1,b))+c; return [str(r),str(Fraction(v)/r)]
    if group=='bounded-queue':
        cap,start,arrive,remove=p; queue=[0]*start; accepted=rejected=0
        for _ in range(arrive):
            if len(queue)<cap: queue.append(1); accepted+=1
            else: rejected+=1
        for _ in range(remove):
            if queue: queue.pop(0)
        return [accepted,rejected,len(queue)]
    raise AssertionError(group)


class ScienceReasoningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        splits,_=v1(); cls.old=[dict(r,preview_split=s) for s,rows in splits.items() for r in rows]
        cls.concepts=v2(cls.old); cls.raw=b''.join(map(canonical,cls.concepts))

    def test_exact_concept_revision(self):
        self.assertEqual(sha(self.raw),PREVIEW_SHA)
        rows,r=review(self.raw)
        self.assertEqual((r['reviewed_records'],r['retained_records'],r['refined_records']),(40,32,8))
        self.assertEqual(len({x['digest'] for x in rows}),40)
        self.assertTrue(all(x['training_eligible'] is False for x in rows))
        self.assertTrue(all(x['original_digest'] in {r['digest'] for r in self.concepts} for x in rows))
        self.assertEqual(sum(r['original_digest']!=r['digest'] for r in rows),8)

    def test_concept_pin_rejects_tamper(self):
        with self.assertRaises(ValueError): review(self.raw+b'\n')

    def test_all_reference_results(self):
        count=0
        for group,variants in CASES.items():
            for params in variants:
                with self.subTest(group=group,params=params):
                    self.assertEqual(solve(group,params)[0],oracle(group,params)); count+=1
        self.assertEqual(count,48)

    def test_bilingual_review_only(self):
        reviewed,_=review(self.raw); rows=preview(self.old+self.concepts+reviewed)
        self.assertEqual(len(rows),96); self.assertEqual(len({r['group_id'] for r in rows}),12)
        self.assertEqual(len({r['case_id'] for r in rows}),48)
        self.assertEqual(len({r['digest'] for r in rows}),96)
        self.assertTrue(all(r['training_eligible'] is False and r['preview_split']=='unassigned' for r in rows))
        for i in range(0,len(rows),2):
            a,b=rows[i:i+2]; self.assertEqual((a['case_id'],a['reference_result']),(b['case_id'],b['reference_result']))
            self.assertEqual({a['language'],b['language']},{'ru','en'})
        self.assertEqual(rows,preview(self.old+self.concepts+reviewed))

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError): preview(preview())

if __name__=='__main__': unittest.main()
