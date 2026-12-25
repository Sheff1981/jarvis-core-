"""Small rank-2 reference tensors backed by scalar autodiff."""
import unittest
from .training_autograd import Value

class Tensor:
    def __init__(self, rows):
        if not rows or not rows[0] or any(len(r)!=len(rows[0]) for r in rows):
            raise ValueError("Invalid rectangular tensor")
        self.shape=(len(rows),len(rows[0]))
        if self.shape[0]*self.shape[1]>4096:
            raise ValueError("Reference tensor budget exceeded")
        self.rows=tuple(tuple(Value.coerce(x) for x in r) for r in rows)

    def __add__(self, other):
        if self.shape!=other.shape:
            raise ValueError("Shape mismatch")
        return Tensor([[a+b for a,b in zip(r,s)] for r,s in zip(self.rows,other.rows)])

    def matmul(self, other):
        m,k=self.shape
        n,p=other.shape
        if k!=n or m*p>4096 or m*k*p>65536:
            raise ValueError("Shape or compute budget mismatch")
        return Tensor([[sum(self.rows[i][t]*other.rows[t][j] for t in range(k))
                        for j in range(p)] for i in range(m)])

    def transpose(self):
        return Tensor(list(zip(*self.rows)))

    def tanh(self):
        return Tensor([[v.tanh() for v in r] for r in self.rows])

    def sum(self):
        return sum(v for r in self.rows for v in r)

    def values(self):
        return [[v.data for v in r] for r in self.rows]

    def gradients(self):
        return [[v.grad for v in r] for r in self.rows]

class TensorTests(unittest.TestCase):
    def test_matmul(self):
        a=Tensor([[1,2],[3,4]])
        b=Tensor([[5],[6]])
        c=a.matmul(b)
        self.assertEqual(c.values(),[[17],[39]])
        c.sum().backward()
        self.assertEqual(a.gradients(),[[5,6],[5,6]])
        self.assertEqual(b.gradients(),[[4],[6]])
    def test_transpose(self):
        a=Tensor([[1,2]])
        self.assertEqual(a.transpose().values(),[[1],[2]])
    def test_add(self):
        a=Tensor([[2]])
        (a+a).sum().backward()
        self.assertEqual(a.gradients(),[[2]])
    def test_invalid(self):
        with self.assertRaises(ValueError):
            Tensor([[1],[2,3]])
        with self.assertRaises(ValueError):
            Tensor([[1,2]]).matmul(Tensor([[1]]))
    def test_activation(self):
        a=Tensor([[0]])
        a.tanh().sum().backward()
        self.assertEqual(a.gradients(),[[1]])

if __name__=="__main__":
    unittest.main()
