import tempfile
import unittest
from pathlib import Path

from jarvis.dialogue_corpus import DialogueCorpus
from jarvis.dataset_factory import export_dataset, verify_dataset
from jarvis.programming_curriculum import LESSONS, course_digest, stage_course, verify_references


class ProgrammingCurriculumTests(unittest.TestCase):
    def test_reference_solutions_pass(self):
        report = verify_references(owner_approved=True)
        self.assertEqual(report["passed"], len(LESSONS))
        self.assertEqual(report["tests"], sum(len(item.cases) for item in LESSONS))
        self.assertFalse(report["weight_training_performed"])

    def test_staging_is_idempotent_and_not_authorized(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "corpus.db"
            with self.assertRaises(PermissionError):
                stage_course(db, expected_sha256=course_digest())
            with self.assertRaises(ValueError):
                stage_course(db, consent=True, expected_sha256="wrong")
            self.assertFalse(db.exists())
            report = stage_course(db, consent=True, expected_sha256=course_digest())
            self.assertEqual(report["added"], len(LESSONS))
            self.assertEqual(stage_course(db, consent=True, expected_sha256=course_digest())["added"], 0)
            corpus = DialogueCorpus(db)
            self.assertEqual(len(corpus.pending(limit=100)), len(LESSONS))
            self.assertEqual(corpus.training_rows(), [])
            with self.assertRaises(ValueError):
                export_dataset(db, Path(d) / "blocked")

    def test_explicit_review_can_export_original_course_in_fixture(self):
        # This is a temporary CI fixture; no real operator approval is inferred.
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "corpus.db"
            report = stage_course(db, consent=True, expected_sha256=course_digest())
            corpus = DialogueCorpus(db)
            for meta in report["examples"]:
                corpus.review(meta["digest"], approved=True)
                corpus.authorize_training(meta["digest"], license_id="LicenseRef-Owner-Training-Grant",
                    source_ref=meta["source_ref"], group_id=meta["group_id"], acquired_at="2025-01-01",
                    reviewed_by="fixture-reviewer", rights_confirmed=True, privacy_reviewed=True)
            out = Path(d) / "dataset"
            manifest = export_dataset(db, out)
            self.assertEqual(manifest["examples"], len(LESSONS))
            self.assertTrue(verify_dataset(out, manifest["dataset_sha256"]))
            self.assertTrue(all(manifest["files"][split+".jsonl"]["examples"] > 0
                for split in ("train", "validation", "test")))

    def test_holdout_is_pinned_and_answers_not_sent_to_model(self):
        import hashlib
        import json
        from jarvis.programming_curriculum import evaluate_holdout
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "holdout.json"
            raw = json.dumps({"schema":1,"cases":[{"id":"fixture",
                "prompt":"Predict a fictional result", "expected":[4,9]}]}).encode()
            path.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            prompts = []
            def answer(prompt):
                prompts.append(prompt)
                return "[4,9]"
            self.assertEqual(evaluate_holdout(answer, path, expected_sha256=digest)["passed"], 1)
            self.assertNotIn("[4,9]", prompts[0])
            self.assertEqual(evaluate_holdout(lambda _: "false", path, expected_sha256=digest)["passed"], 0)
            with self.assertRaises(ValueError):
                evaluate_holdout(answer, path, expected_sha256="wrong")

    def test_strict_course_build_uses_only_original_course(self):
        import hashlib
        import json
        from jarvis.programming_curriculum import build_course_dataset
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            holdout = root / "holdout.json"
            raw = json.dumps({"schema": 1, "cases": [
                {"id": "held", "prompt": "Evaluate a separate expression", "expected": "holdout-only-marker"}
            ]}).encode()
            holdout.write_bytes(raw)
            opts = dict(expected_course_sha256=course_digest(), holdout_path=holdout,
                        expected_holdout_sha256=hashlib.sha256(raw).hexdigest(),
                        acquired_at="2025-01-01", reviewed_by="fixture-reviewer",
                        owner_approved=True, rights_confirmed=True, privacy_reviewed=True)
            out = root / "dataset"
            with self.assertRaises(PermissionError):
                build_course_dataset(out, **dict(opts, rights_confirmed=False))
            self.assertFalse(out.exists())
            result = build_course_dataset(out, **opts)
            self.assertEqual(result["dataset"]["examples"], len(LESSONS))
            self.assertTrue(result["same_snapshot_reproducible"])
            self.assertFalse(result["holdout_exported"])
            for p in out.iterdir():
                self.assertNotIn(b"holdout-only-marker", p.read_bytes())
            with self.assertRaises(FileExistsError):
                build_course_dataset(out, **opts)

    def test_strict_course_build_rejects_holdout_overlap(self):
        import hashlib
        import json
        from jarvis.programming_curriculum import build_course_dataset
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            holdout = root / "holdout.json"
            raw = json.dumps({"schema": 1, "cases": [
                {"id": "held", "prompt": LESSONS[0].task, "expected": 0}
            ]}).encode()
            holdout.write_bytes(raw)
            with self.assertRaises(ValueError):
                build_course_dataset(root / "dataset", expected_course_sha256=course_digest(),
                    holdout_path=holdout, expected_holdout_sha256=hashlib.sha256(raw).hexdigest(),
                    acquired_at="2025-01-01", reviewed_by="fixture-reviewer",
                    owner_approved=True, rights_confirmed=True, privacy_reviewed=True)
            self.assertFalse((root / "dataset").exists())
