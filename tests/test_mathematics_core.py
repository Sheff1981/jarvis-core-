import unittest
from fractions import Fraction
from jarvis.mathematics_core import calculate


class MathematicsCoreTests(unittest.TestCase):
    def check(self, op, expected, **kwargs):
        r = calculate(op, kwargs)
        self.assertEqual(r.values, expected)
        self.assertEqual(r.version, 1)
        return r

    def test_fraction_arithmetic(self):
        self.check('add', ('1/2',), a='1/3', b='1/6')
        self.check('subtract', ('-1/4',), a='0.5', b='3/4')
        self.check('multiply', ('6/5',), a='3/5', b=2)
        self.check('divide', ('3/2',), a=3, b=2)

    def test_linear(self):
        self.check('linear', ('2/3',), a=3, b=-2)

    def test_pivot_and_residual(self):
        self.check('system', ('2','3'), matrix=[[0,1],[2,1]], rhs=[3,7])
        self.check('system', ('1/3','2/3'), matrix=[[1,1],[2,-1]], rhs=[1,0])

    def test_geometry(self):
        self.check('rectangle', ('15/2','11'), width='5/2', height=3)

    def test_polynomial(self):
        self.check('polynomial', ('17',), coefficients=[1,2,3], x=2)

    def test_calculus(self):
        self.check('derivative', ('2','6'), coefficients=[1,2,3])
        self.check('derivative', ('0',), coefficients=[9])
        self.check('integral', ('2/3',), coefficients=[0,0,2], lower=0, upper=1)
        self.check('integral', ('-2/3',), coefficients=[0,0,2], lower=1, upper=0)

    def test_statistics(self):
        self.check('statistics', ('2','2','2/3'), values=[3,1,2])
        self.check('statistics', ('5/2','5/2','5/4'), values=[4,1,3,2])

    def test_root_bracket(self):
        r = calculate('bisect', dict(coefficients=[-2,0,1], lower=1, upper=2))
        a,b = map(Fraction,r.values)
        self.assertFalse(r.exact)
        self.assertLessEqual(a*a,2)
        self.assertGreaterEqual(b*b,2)
        self.assertEqual(b-a,Fraction(1,2**24))
        self.assertTrue(self.check('bisect', ('1','1'), coefficients=[-1,1],lower=1,upper=2).exact)

    def test_invalid_inputs(self):
        for op, args in [('divide',dict(a=1,b=0)),('linear',dict(a=0,b=0)),
                         ('system',dict(matrix=[[1,1],[2,2]],rhs=[1,2])),
                         ('system',dict(matrix=[[1,1]],rhs=[1])),
                         ('rectangle',dict(width=-1,height=3)),
                         ('statistics',dict(values=[])),('statistics',dict(values=[1]*33)),
                         ('bisect',dict(coefficients=[1,0,1],lower=-1,upper=1)),
                         ('add',dict(a=True,b=1)),('add',dict(a=1.2,b=1)),
                         ('add',dict(a='__import__("os")',b=1)),
                         ('add',dict(a='1/0',b=1)),('add',dict(a=10**100,b=1)),
                         ('add',dict(a=1,b=1,extra=0)),('unknown',{})]:
            with self.subTest(op=op,args=args), self.assertRaises(ValueError):
                calculate(op,args)
