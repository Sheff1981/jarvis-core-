import unittest
from fractions import Fraction
from random import Random
from jarvis.mathematics_core import calculate

class IndependentMathematicsTests(unittest.TestCase):
    def test_rational_identities(self):
        rng = Random(20261225)
        for _ in range(100):
            a = Fraction(rng.randint(-100,100), rng.randint(1,20))
            b = Fraction(rng.randint(-100,100), rng.randint(1,20))
            for op, expected in (("add",a+b),("subtract",a-b),("multiply",a*b)):
                with self.subTest(op=op,a=a,b=b):
                    self.assertEqual(calculate(op,{"a":str(a),"b":str(b)}).values,(str(expected),))
    def test_polynomial_direct_sum(self):
        rng = Random(42)
        for _ in range(100):
            c = [rng.randint(-10,10) for _ in range(6)]
            x = rng.randint(-5,5)
            expected = sum(v*x**i for i,v in enumerate(c))
            self.assertEqual(calculate("polynomial",{"coefficients":c,"x":x}).values,(str(expected),))
    def test_known_system(self):
        self.assertEqual(calculate("system",{"matrix":[[0,2],[3,4]],"rhs":[6,15]}).values,("1","3"))
    def test_singular_system(self):
        with self.assertRaises(ValueError):
            calculate("system",{"matrix":[[1,2],[2,4]],"rhs":[3,6]})
    def test_integral_orientation(self):
        self.assertEqual(calculate("integral",{"coefficients":[0,0,3],"lower":2,"upper":0}).values,("-8",))
    def test_root_bracket(self):
        r = calculate("bisect",{"coefficients":[-2,0,1],"lower":1,"upper":2})
        a,b = map(Fraction,r.values)
        self.assertLessEqual(a*a,2)
        self.assertGreaterEqual(b*b,2)
        self.assertLessEqual(b-a,Fraction(1,2**24))
    def test_invalid_inputs(self):
        for a in (True,1.5,"1/0","1e5","__import__('os')"):
            with self.subTest(a=a), self.assertRaises(ValueError):
                calculate("add",{"a":a,"b":1})

if __name__ == "__main__":
    unittest.main()
