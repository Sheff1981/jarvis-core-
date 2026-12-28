import tempfile
import json
import os
import shutil
import subprocess
from contextlib import chdir
from unittest.mock import patch
from pathlib import Path
import unittest
from train_135m_recovery import choose_parent, gate, recover, train, verify_parent, write_checksums
from continual_retention import curriculum, load_baseline, parse_exam, read_tsv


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


class ContinualRetentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "native-reference/corpora/dialogue-ru-v2"
        cls.train_data = (source / "train.tsv").read_bytes()
        cls.exam_data = (source / "validation.tsv").read_bytes()
        cls.suite, cls.replay = curriculum(cls.train_data, cls.exam_data)
        cls.questions = list(cls.suite)

    def transcript(self, mastered, prefix="EXAM", total=12):
        rows = []
        for q, expected in list(self.suite.items())[:total]:
            correct = q in mastered
            generated = expected if correct else "Другая строка."
            rows.append(f"{prefix} question={json.dumps(q, ensure_ascii=False)} generated={json.dumps(generated, ensure_ascii=False)} expected={json.dumps(expected, ensure_ascii=False)} exact={str(correct).lower()} status=Ok(Eos)")
        rows.append(f"{prefix}_RESULT exact={len(set(mastered) & set(self.questions[:total]))} total={total}")
        return "\n".join(rows)

    def baseline(self):
        return load_baseline(400, {"passed": True, "exam_after": 5},
            self.transcript(self.questions[:5], total=6), self.train_data, self.exam_data)

    def round_log(self, baseline, before, after, size=16, period=4):
        base = log(period, updates=size, start=baseline.start)
        base = "\n".join(line for line in base.splitlines() if not line.startswith("EXAM"))
        return "\n".join([base, self.transcript(before, "EXAM_BEFORE"),
            self.transcript(after), f"REPLAY_CURSOR start={baseline.cursor} end={baseline.cursor+size-size//period} windows=84"])

    def test_broad_resume_and_accounting(self):
        b = self.baseline()
        def sample(n):
            k = n // 20
            text = self.round_log(b, self.questions[:5], self.questions[:5], n, 20)
            return (text.replace(f"replay_updates={19*k} corpus_updates={k}", f"replay_updates={k} corpus_updates={14*k}")
                    .replace(f"end={19*k} windows", f"end={k} windows")
                    + f"\nHISTORY updates={5*k} targets=60 cursor=120:3 completed_frames=1")
        for size in (20, 40):
            text = sample(size)
            info = gate(text, 400, size, 20, baseline=b)
            self.assertTrue(info["passed"])
            self.assertEqual(info["history_cursor"], "120:3")
            self.assertEqual(info["continual"]["replay_cursor"], size // 20)
            self.assertEqual(info["replay_targets"], 20)
            for invalid in ("", "HISTORY updates=0 targets=60 cursor=120:3 completed_frames=1"):
                with self.assertRaises(ValueError):
                    gate(text.split("HISTORY")[0]+invalid, 400, size, 20, baseline=b)
        with tempfile.TemporaryDirectory() as tmp:
            def attempt(i, n, period, scale):
                out = Path(tmp) / str(i)
                out.mkdir()
                text = sample(n)
                return out, text.replace("AFTER loss=1.0", "AFTER loss=1.5") if i == 1 else text
            _, info = recover(400, 40, attempt, Path(tmp)/"diag", baseline=b)
            self.assertEqual(info["end_step"], 420)
            self.assertEqual(info["continual"]["replay_cursor"], 1)

    def test_stratified_replay_preserves_all_rows_and_has_no_exam_prompts(self):
        rows = read_tsv(self.replay)
        self.assertEqual(len(rows), 84)
        self.assertEqual(set(rows), set(read_tsv(self.train_data)))
        for i in range(0, 84, 12):
            self.assertEqual(len({a for _, a in rows[i:i+12]}), 12)
        self.assertEqual(curriculum(self.train_data, self.exam_data)[1], self.replay)
        with self.assertRaisesRegex(ValueError, "leaked"):
            first_q = read_tsv(self.train_data)[0][0]
            modified = self.exam_data.decode().replace(self.questions[0], first_q.upper(), 1)
            curriculum(self.train_data, modified.encode())

    def test_legacy_migration_and_new_skill_survive_next_round(self):
        b = self.baseline()
        self.assertEqual(len(b.mastered), 5)
        self.assertEqual(b.cursor, 0)
        before, after = self.questions[:5], self.questions[:7]
        first = self.round_log(b, before, after)
        info = gate(first, 400, 16, 4, baseline=b)
        self.assertTrue(info["passed"])
        self.assertEqual(info["exam_total"], 12)
        state = info["continual"]
        self.assertEqual(state["replay_cursor"], 12)
        self.assertEqual(state["mastered"][after[-1]]["first_verified_step"], 416)
        following = load_baseline(416, info, first, self.train_data, self.exam_data)
        self.assertEqual(following.cursor, 12)
        self.assertEqual(following.mastered, state["mastered"])
        lost = after[1:] + [self.questions[7]]
        second = gate(self.round_log(following, after, lost, size=8),
                      416, 8, 4, baseline=following)
        self.assertFalse(second["passed"])
        self.assertEqual(second["exam_before"], second["exam_after"])
        self.assertEqual(second["continual"]["lost_skills"], [after[0]])
        self.assertEqual(following.mastered, state["mastered"])

    def test_parent_must_reproduce_legacy_skills(self):
        b = self.baseline()
        before = self.questions[1:6]
        with self.assertRaisesRegex(ValueError, "Accepted parent"):
            gate(self.round_log(b, before, before), 400, 16, 4, baseline=b)
        with self.assertRaisesRegex(ValueError, "Legacy checkpoint exam mismatch"):
            load_baseline(400, {"passed": True, "exam_after": 4},
                self.transcript(self.questions[:5], total=6), self.train_data, self.exam_data)
        with self.assertRaisesRegex(ValueError, "pre-400"):
            load_baseline(368, {"passed": True}, "", self.train_data, self.exam_data)

    def test_cursor_and_exam_integrity_fail_closed(self):
        b = self.baseline()
        text = self.round_log(b, self.questions[:5], self.questions[:5])
        with self.assertRaisesRegex(ValueError, "Replay cursor"):
            gate(text.replace("end=12 windows=84", "end=11 windows=84"), 400, 16, 4, baseline=b)
        with self.assertRaisesRegex(ValueError, "suite mismatch"):
            gate(text.replace('expected="Привет!"', 'expected="Другой ответ!"'), 400, 16, 4, baseline=b)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            parse_exam(self.transcript(self.questions[:5], total=6), "EXAM", 12, self.suite)
        info = gate(text, 400, 16, 4, baseline=b)
        info["continual"]["suite_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "schema/curriculum"):
            load_baseline(416, info, text, self.train_data, self.exam_data)

    def test_rejected_attempt_does_not_consume_replay_cursor(self):
        baseline = self.baseline()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seen = []
            def attempt(i, size, period, scale):
                seen.append(baseline.cursor)
                path = root / f"candidate-{i}"
                path.mkdir()
                before = self.questions[:5]
                after = self.questions[1:6] if i == 1 else before
                return path, self.round_log(baseline, before, after, size, period)
            accepted, info = recover(400, 16, attempt, root / "diag", baseline=baseline)
            self.assertEqual(seen, [0, 0])
            self.assertEqual(info["end_step"], 408)
            self.assertEqual(info["continual"]["replay_cursor"], 6)
            self.assertFalse((root / "candidate-1").exists())
            self.assertTrue(accepted.exists())


    @unittest.skipUnless(os.name == "posix" and shutil.which("sha256sum"), "POSIX checksum integration")
    def test_controller_checkpoint_migration_and_retry_integration(self):
        # Exercise the actual controller, filesystem checksums, promotion and
        # subsequent ledger restore. The native executable is a small fixture;
        # actual Rust training remains the responsibility of GitHub Actions.
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch.dict(os.environ,
                {"GITHUB_RUN_ID": "999", "GITHUB_SHA": "fixture"}):
            parent = Path("previous")
            parent.mkdir()
            b = self.baseline()
            source = Path("native-reference/corpora/dialogue-ru-v2")
            source.mkdir(parents=True)
            (source / "train.tsv").write_bytes(self.train_data)
            (source / "validation.tsv").write_bytes(self.exam_data)
            for name in ("trainer.jrvt", "vocab.jrvbpe", "dataset-manifest.json",
                         "FRAME_SHA256SUMS", "DATASET_SHA256SUMS"):
                (parent / name).write_text("fixture")
            (parent / "cursor.txt").write_text("400 100 0\n")
            (parent / "manifest.txt").write_text("steps=400\n")
            (parent / "retention.txt").write_text("retention=PASS\n")
            (parent / "retention.json").write_text(json.dumps({"passed": True, "exam_after": 5,
                "anchor": {"old": [1.0, 0.8, 54], "corpus": [4, 0.4, 369]}}))
            (parent / "training.txt").write_text(self.transcript(self.questions[:5], total=6))
            write_checksums(parent, sorted(p.name for p in parent.iterdir()))
            original = (parent / "SHA256SUMS").read_bytes()
            Path("normalized").mkdir()
            Path("normalized/manifest.json").write_text("{}")
            for name in ("train.jrvdlg", "validation.jrvdlg"):
                Path(name).write_text("fixture")
            Path("mock-attempt-1.log").write_text(self.round_log(b, self.questions[:5], self.questions[1:6], 16, 4))
            Path("mock-attempt-2.log").write_text(self.round_log(b, self.questions[:5], self.questions[:6], 8, 4))
            executable = Path("native-reference/target/release/jarvis-dialogue-mass")
            executable.parent.mkdir(parents=True)
            executable.write_text(r"""#!/usr/bin/env python3
import os, sys
from pathlib import Path
assert os.environ["JARVIS_EXAM_LIMIT"] == "12"
assert os.environ["JARVIS_REPLAY_CURSOR"] == "0"
assert Path(sys.argv[2]).name == "replay-curriculum.tsv"
assert Path(sys.argv[7]).parent.name == "previous"
out = Path(sys.argv[8])
(out / "trainer.jrvt").write_text("fixture")
(out / "cursor.txt").write_text(f"{400+int(sys.argv[6])} 120 0\n")
print(Path("mock-"+out.name+".log").read_text())
""")
            executable.chmod(0o755)
            train(400, 16, 123, "jarvis-135m-mass-candidate-400")
            self.assertEqual((parent / "SHA256SUMS").read_bytes(), original)
            self.assertFalse(Path("attempt-1").exists())
            result = Path("result")
            verify_parent(result, 408)
            info = json.loads((result / "retention.json").read_text())
            self.assertTrue(info["passed"])
            self.assertEqual(info["end_step"], 408)
            self.assertEqual(info["continual"]["replay_cursor"], 6)
            self.assertEqual(len(info["continual"]["mastered"]), 6)
            next_baseline = load_baseline(408, info, (result / "training.txt").read_text(),
                                          self.train_data, self.exam_data)
            self.assertEqual(next_baseline.cursor, 6)
            self.assertEqual(len(next_baseline.mastered), 6)
            self.assertIn("steps=408", (result / "manifest.txt").read_text())
            # Unsealed metadata may not be accepted.
            (result / "retention.json").write_text("{}")
            with self.assertRaises(subprocess.CalledProcessError):
                verify_parent(result, 408)


if __name__ == "__main__":
    unittest.main()
