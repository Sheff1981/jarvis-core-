"""Frozen v0.4.6.7 cycle evaluation. Retired after first use, replay only."""
import json
import math
import unittest

from .training_position import PositionFreeModel

CYCLES = ("0132", "0213", "0231", "0312", "0321")
SEEDS = (101, 202, 303)
LENGTHS = (6, 7, 8)


def rotations(cycle):
    tokens = tuple(map(int, cycle))
    return [tokens[i:] + tokens[:i] for i in range(4)]


def examples(cycle, length):
    for rotation in rotations(cycle):
        yield (rotation * 2)[:length], rotation[length % 4]


def score(model, cycle, length):
    correct = 0
    losses = []
    for prefix, target in examples(cycle, length):
        logits = model.logits(prefix).values()[-1]
        peak = max(logits)
        correct += logits.index(peak) == target
        losses.append(math.log(sum(math.exp(x - peak) for x in logits)) + peak - logits[target])
    return {"correct": correct, "targets": len(losses), "loss": sum(losses) / len(losses)}


def aggregate(rows):
    total = sum(r["targets"] for r in rows)
    correct = sum(r["correct"] for r in rows)
    return {"targets": total, "correct": correct, "accuracy": correct / total,
            "loss": sum(r["loss"] * r["targets"] for r in rows) / total}


def passes(row):
    return row["accuracy"] >= 0.75 and row["loss"] < math.log(4)


def trial(cycle, seed):
    model = PositionFreeModel(vocab=4, d=4, context=8, layers=1, seed=seed)
    train = rotations(cycle)
    for step in range(160):
        model.train_step(train[step % len(train)])
    scores = {n: score(model, cycle, n) for n in LENGTHS}
    metrics = aggregate(scores.values())
    return {"cycle": cycle, "seed": seed, "by_length": scores,
            **metrics, "passed": passes(metrics)}


def run():
    runs = [trial(c, s) for c in CYCLES for s in SEEDS]
    return {"partition": "retired_transfer", "runs": runs, "overall": aggregate(runs),
            "by_length": {n: aggregate([r["by_length"][n] for r in runs]) for n in LENGTHS},
            "transfer_pass": all(r["passed"] for r in runs), "production_accepted": False}


class TransferTests(unittest.TestCase):
    def test_examples(self):
        for c in CYCLES:
            self.assertEqual(len(set(rotations(c))), 4)
            self.assertNotIn((0, 1, 2, 3), rotations(c))
            for n in LENGTHS:
                cases = list(examples(c, n))
                self.assertEqual(sorted(t for _, t in cases), list(range(4)))
                for prefix, target in cases:
                    self.assertEqual(len(prefix), n)
                    self.assertEqual(target, prefix[-4])

    def test_uniform(self):
        class Uniform:
            def logits(self, prefix):
                return self

            def values(self):
                return [[0.0] * 4]

        row = aggregate([score(Uniform(), "0132", n) for n in LENGTHS])
        self.assertEqual((row["correct"], row["targets"]), (3, 12))
        self.assertAlmostEqual(row["loss"], math.log(4))

    def test_gate(self):
        self.assertTrue(passes(dict(accuracy=0.75, loss=1)))
        self.assertFalse(passes(dict(accuracy=0.75, loss=math.log(4))))
        self.assertFalse(passes(dict(accuracy=8/12, loss=0.5)))


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
