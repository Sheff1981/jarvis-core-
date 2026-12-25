"""Paired positional encoding ablation on the development benchmark."""
import json
import math
import unittest

from .training_autograd import Value
from .training_benchmark import TRAIN, evaluate
from .training_language import LanguageModel
from .training_optimizer import AdamW


def shared_parameters(model):
    excluded = {id(p) for row in model.positions for p in row}
    return [p for p in model.params if id(p) not in excluded]


class FrozenPositionModel(LanguageModel):
    def __init__(self, **kwargs):
        # Consume the same RNG draws as the reference before removing positions.
        super().__init__(**kwargs)
        self.params = shared_parameters(self)
        d = len(self.positions[0])
        self.positions = [
            [Value(self.encoding(i, j, d)) for j in range(d)]
            for i in range(self.context)
        ]
        self.optimizer = AdamW(len(self.params), lr=0.01, decay=0)

    def train_step(self, sequence):
        loss = super().train_step(sequence)
        for row in self.positions:
            for p in row:
                p.grad = 0.0
        return loss


class FixedPositionModel(FrozenPositionModel):
    @staticmethod
    def encoding(i, j, d):
        return (math.sin if j % 2 == 0 else math.cos)(i / 10000 ** (2 * (j // 2) / d))


class PositionFreeModel(FrozenPositionModel):
    """Zero additive signal, retaining the original causal attention mask."""
    @staticmethod
    def encoding(i, j, d):
        return 0.0


VARIANTS = (LanguageModel, FixedPositionModel, PositionFreeModel)


def paired_models(seed):
    models = [cls(vocab=4, d=4, context=8, layers=1, seed=seed) for cls in VARIANTS]
    reference = [p.data for p in shared_parameters(models[0])]
    for model in models[1:]:
        if [p.data for p in model.params] != reference:
            raise AssertionError("Shared initialization differs")
    return models


def summarize(scores):
    return {
        "accuracy": sum(s["accuracy"] for s in scores) / len(scores),
        "loss": sum(s["loss"] for s in scores) / len(scores),
        "development_pass": all(
            s["accuracy"] >= 0.75 and s["loss"] < math.log(4) for s in scores
        ),
    }


def run():
    results = []
    for seed in (42, 43, 44):
        for model in paired_models(seed):
            before = evaluate(model)
            frozen = [p.data for row in model.positions for p in row]
            for step in range(160):
                model.train_step(TRAIN[step % len(TRAIN)])
            if isinstance(model, FrozenPositionModel):
                if frozen != [p.data for row in model.positions for p in row]:
                    raise AssertionError("Frozen positions changed")
            results.append({
                "seed": seed, "variant": type(model).__name__,
                "parameters": len(model.params), "before": before, "after": evaluate(model),
            })
    summary = {
        cls.__name__: summarize([r["after"] for r in results if r["variant"] == cls.__name__])
        for cls in VARIANTS
    }
    return {"partition": "development", "runs": results, "summary": summary,
            "production_accepted": False}


class PositionTests(unittest.TestCase):
    def test_pairing(self):
        models = paired_models(43)
        self.assertEqual([len(m.params) for m in models], [320, 288, 288])
        for m in models[1:]:
            self.assertEqual(m.params, shared_parameters(m))

    def test_no_signal(self):
        m = PositionFreeModel(vocab=4, layers=1)
        m.train_step(TRAIN[0])
        self.assertTrue(all(p.data == p.grad == 0 for row in m.positions for p in row))
        rows = m.logits([2, 2, 2]).values()
        for a, b in zip(rows[0], rows[-1]):
            self.assertAlmostEqual(a, b)

    def test_gate_requires_each_seed(self):
        good = {"accuracy": 1, "loss": 0.1}
        for bad in ({"accuracy": 0.625, "loss": 0.1},
                    {"accuracy": 1, "loss": math.log(4)}):
            self.assertFalse(summarize([good, good, bad])["development_pass"])
        self.assertTrue(summarize([good])["development_pass"])


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
