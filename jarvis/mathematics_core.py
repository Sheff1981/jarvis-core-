"""Bounded, deterministic school mathematics. No eval, model or external services.

Inputs are integers or rational strings; results are exact fractions. The typed
interface is intentionally not an automatic agent tool or hardware controller.
"""
from dataclasses import dataclass
from fractions import Fraction
import re

VERSION = 1
MAX_ITEMS = 32
MAX_BITS = 4096
_NUMBER = re.compile(r"[+-]?\d{1,32}(?:/[1-9]\d{0,31}|\.\d{1,32})?", re.ASCII)


def number(value):
    if type(value) is int and value.bit_length() <= 108:
        return Fraction(value)
    if type(value) is str and len(value) <= 66 and _NUMBER.fullmatch(value):
        return Fraction(value)
    raise ValueError("Expected bounded integer or rational string")


def vector(values):
    if type(values) not in (list, tuple) or not 1 <= len(values) <= MAX_ITEMS:
        raise ValueError("Expected 1–32 numbers")
    return tuple(map(number, values))


def checked(value):
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_BITS:
        raise ValueError("Result exceeds arithmetic budget")
    return value


def polynomial(coefficients, x):
    result = Fraction(0)
    for coefficient in reversed(coefficients):
        result = checked(result * x + coefficient)
    return result


def linear_system(matrix, rhs):
    b = vector(rhs)
    n = len(b)
    if n > 8 or type(matrix) not in (list, tuple) or len(matrix) != n:
        raise ValueError("Expected square system of size 1–8")
    rows = tuple(vector(row) for row in matrix)
    if any(len(row) != n for row in rows):
        raise ValueError("Expected square system")
    a = [list(row) + [v] for row, v in zip(rows, b)]
    for i in range(n):
        pivot = next((j for j in range(i, n) if a[j][i]), None)
        if pivot is None:
            raise ValueError("No unique solution")
        a[i], a[pivot] = a[pivot], a[i]
        v = a[i][i]
        a[i] = [checked(x / v) for x in a[i]]
        for j in range(n):
            if j != i:
                v = a[j][i]
                a[j] = [checked(x - v * y) for x, y in zip(a[j], a[i])]
    result = tuple(row[-1] for row in a)
    if any(sum(x * y for x, y in zip(row, result)) != v for row, v in zip(rows, b)):
        raise ArithmeticError("Residual verification failed")
    return result


@dataclass(frozen=True)
class MathResult:
    operation: str
    values: tuple[str, ...]
    method: str
    exact: bool = True
    version: int = VERSION


def calculate(operation, arguments):
    """Strict data-only contract; rationals encoded as canonical strings."""
    if type(operation) is not str or type(arguments) is not dict:
        raise ValueError("Invalid request")
    def args(*keys):
        if set(arguments) != set(keys):
            raise ValueError("Unexpected or missing arguments")
        return tuple(arguments[k] for k in keys)
    exact = True
    if operation in ("add", "subtract", "multiply", "divide"):
        a, b = map(number, args("a", "b"))
        if operation == "add": v = a + b
        elif operation == "subtract": v = a - b
        elif operation == "multiply": v = a * b
        else:
            if not b: raise ValueError("Division by zero")
            v = a / b
        result, method = (v,), "rational arithmetic"
    elif operation == "linear":
        a, b = map(number, args("a", "b"))
        if not a: raise ValueError("No unique solution")
        result, method = (-b / a,), "ax+b=0"
    elif operation == "system":
        result, method = linear_system(*args("matrix", "rhs")), "Gauss-Jordan with residual check"
    elif operation == "rectangle":
        a, b = map(number, args("width", "height"))
        if min(a, b) <= 0: raise ValueError("Lengths must be positive")
        result, method = (a*b, 2*(a+b)), "area, perimeter in consistent units"
    elif operation == "polynomial":
        c, x = args("coefficients", "x")
        result, method = (polynomial(vector(c), number(x)),), "Horner; ascending powers"
    elif operation == "derivative":
        c = vector(args("coefficients")[0])
        result, method = tuple(i*v for i,v in enumerate(c) if i) or (Fraction(0),), "power rule; ascending powers"
    elif operation == "integral":
        c, a, b = args("coefficients", "lower", "upper")
        p = (Fraction(0),) + tuple(v/i for i,v in enumerate(vector(c),1))
        result, method = (polynomial(p, number(b))-polynomial(p,number(a)),), "definite integral of polynomial"
    elif operation == "statistics":
        data = sorted(vector(args("values")[0]))
        n = len(data)
        mean = sum(data)/n
        median = (data[(n-1)//2]+data[n//2])/2
        result, method = (mean, median, sum((x-mean)**2 for x in data)/n), "mean, median, population variance"
    elif operation == "bisect":
        c, a, b = args("coefficients", "lower", "upper")
        c, a, b = vector(c), number(a), number(b)
        if a >= b: raise ValueError("Invalid interval")
        fa, fb = polynomial(c,a), polynomial(c,b)
        if fa == 0: b = a
        elif fb == 0: a = b
        elif (fa > 0) == (fb > 0): raise ValueError("Root not bracketed")
        else:
            for _ in range(24):
                m = (a+b)/2
                fm = polynomial(c,m)
                if not fm: a = b = m; break
                if (fa > 0) == (fm > 0): a, fa = m, fm
                else: b, fb = m, fm
        result, method, exact = (a,b), "root bracket; 24 bisections", a == b
    else:
        raise ValueError("Unsupported operation")
    return MathResult(operation, tuple(str(checked(v)) for v in result), method, exact)
