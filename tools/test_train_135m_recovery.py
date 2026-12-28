import tempfile
from pathlib import Path
import unittest
from train_135m_recovery import choose_parent, gate, recover


def log(period=4, old_loss=1.0, old_accuracy=0.8, corpus_accuracy=0.4, lost=False, updates=32, start=336):
    lines = ["VALIDATION_BEFORE loss=1.0 accuracy=0.8 tokens=54",
             f"VALIDATION_AFTER loss={old_loss} accuracy={old_accuracy} tokens=54",
             "CORPUS_VALIDATION_BEFORE loss=4 accuracy=0.4 tokens=369 windows=8",
             f"CORPUS_VALIDATION_AFTER loss=4 accuracy={corpus_accuracy} tokens=369 windows=8",
             f"MASS_COUNTS replay_updates={updates-updates//period} corpus_updates={updates//period} frames_touched=2 supervised_targets=200 corpus_targets=120 input_tokens=500",
             f"PASS resumed_checkpoint steps={start+updates} parameters=135285504"]
    for prefix in ("EXAM_BEFORE", "EXAM"):
        flags = [True, True, True, True, False, False]
        if lost and prefix == "EXAM":
            flags = [False, True, True, True, True, False]
        for i, ok in enumerate(flags):
            lines.append(f'{prefix} question="q{i}" generated="a" expected="b" exact={str(ok).lower()} status=Ok(Eos)')
        lines.append(f"{prefix}_RESULT exact={sum(flags)} total=6")
    return "\n".join(lines)


class RecoveryTests(unittest.TestCase):
    def test_gate_requires_both_validations_and_preserves_every_correct_answer(self):
        self.assertTrue(gate(log(), 336, 32, 4)["passed"])
        self.assertFalse(gate(log(old_loss=1.055), 336, 32, 4)["passed"])
        self.assertFalse(gate(log(old_accuracy=0.79), 336, 32, 4)["passed"])
        self.assertFalse(gate(log(corpus_accuracy=0.39), 336, 32, 4)["passed"])
        self.assertFalse(gate(log(lost=True), 336, 32, 4)["passed"])
        with self.assertRaises(ValueError):
            gate(log().replace("tokens=369", "tokens=0"), 336, 32, 4)
        with self.assertRaises(ValueError):
            gate(log().replace("loss=1.0", "loss=nan"), 336, 32, 4)
        with self.assertRaises(ValueError):
            gate(log(), 336, 32, 8)

    def test_chain_anchor_prevents_cumulative_loss_drift(self):
        anchor = {"old": [0.96, 0.8, 54], "corpus": [4, 0.4, 369]}
        self.assertFalse(gate(log(old_loss=1.04),336,32,4,anchor)["passed"])
        self.assertTrue(gate(log(old_loss=1.0),336,32,4,anchor)["passed"])

    def test_retries_same_parent_and_only_keeps_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            parent.write_text("unchanged")
            seen = []
            def attempt(i, size, period, scale):
                self.assertEqual(parent.read_text(), "unchanged")
                seen.append((i, size, period, scale))
                output = root / f"candidate-{i}"
                output.mkdir()
                (output / "weights").write_text("candidate")
                return output, log(period, old_loss=1.07 if i == 1 else 1, updates=size)
            accepted, info = recover(336, 16, attempt, root / "diag")
            self.assertEqual(seen, [(1, 16, 4, .125), (2, 8, 4, .0625)])
            self.assertEqual(info["attempt"], 2)
            self.assertEqual(info["end_step"], 344)
            self.assertEqual(info["updates"], 8)
            self.assertTrue(accepted.exists())
            self.assertFalse((root / "candidate-1").exists())

    def test_all_rejections_stop_and_discard_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def attempt(i, size, period, scale):
                output = root / f"candidate-{i}"
                output.mkdir()
                return output, log(period, old_loss=1.07, updates=size)
            with self.assertRaises(RuntimeError):
                recover(336, 16, attempt, root / "diag")
            self.assertEqual(len(list((root / "diag").glob("*.json"))), 4)
            self.assertFalse(list(root.glob("candidate-*")))

    def test_shortest_fallback_and_new_cursor_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def attempt(i, size, period, scale):
                output = root / f"candidate-{i}"
                output.mkdir()
                return output, log(period, lost=i < 4, updates=size, start=400)
            accepted, info = recover(400, 16, attempt, root / "diag")
            self.assertEqual(info["attempt"], 4)
            self.assertEqual(info["end_step"], 404)
            self.assertEqual(info["corpus_updates"], 2)
            self.assertEqual(list(root.glob("candidate-*")), [accepted])

    def test_technical_error_does_not_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            seen = []
            def attempt(i, size, period, scale):
                seen.append(i)
                raise OSError("bad checkpoint")
            with self.assertRaises(OSError):
                recover(336, 16, attempt, Path(tmp) / "diag")
            self.assertEqual(seen, [1])

    def test_resume_only_accepted_and_no_silent_rollback(self):
        def a(name, expired=False):
            return {"name": name, "expired": expired}
        self.assertEqual(choose_parent([(1,[a("jarvis-135m-mass-candidate-368")])])[0],336)
        self.assertEqual(choose_parent([(2,[a("jarvis-135m-mass-candidate-368"),a("jarvis-135m-accepted-368")])]), (368,2,"jarvis-135m-mass-candidate-368"))
        with self.assertRaises(RuntimeError):
            choose_parent([(2,[a("jarvis-135m-accepted-368"),a("jarvis-135m-mass-candidate-368",True)])])


if __name__ == "__main__":
    unittest.main()
