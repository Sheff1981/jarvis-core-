import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from jarvis.dataset_factory import export_dataset, verify_dataset
from jarvis.dialogue_benchmark import CASES
from jarvis.dialogue_corpus import DialogueCorpus
from jarvis.dialogue_export import export_jsonl


class DatasetFactoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "dialogues.db"
        self.corpus = DialogueCorpus(self.db)

    def approved(self, user, reply, group, *, authorize=True, source=None):
        self.corpus.submit(user, reply, source="curated", consent=True)
        digest = self.corpus.pending()[0]["digest"]
        self.corpus.review(digest, approved=True)
        if authorize:
            self.authorize(digest, group, source=source)
        return digest

    def authorize(self, digest, group, *, source=None, **changes):
        rights = dict(license_id="CC0-1.0", source_ref=source or "synthetic:" + group,
                      group_id=group, acquired_at="2025-01-01", reviewed_by="fixture-reviewer",
                      rights_confirmed=True, privacy_reviewed=True)
        rights.update(changes)
        self.corpus.authorize_training(digest, **rights)

    def three(self):
        return [self.approved("Вопрос " + name, "Ответ " + name, name)
                for name in ("alpha", "beta", "gamma")]

    def test_explicit_training_authorization_required(self):
        digest = self.approved("Вопрос", "Ответ", "g", authorize=False)
        self.assertEqual(self.corpus.training_rows(), [])
        result = export_jsonl(self.db, self.root / "preview.jsonl", min_examples=1)
        self.assertFalse(result["training_eligible"])
        with self.assertRaises(PermissionError):
            self.authorize(digest, "g", rights_confirmed=False)
        with self.assertRaises(ValueError):
            self.authorize(digest, "g", license_id="unknown")
        self.authorize(digest, "g")
        self.assertEqual(len(DialogueCorpus(self.db).training_rows()), 1)

    def test_pending_and_legacy_migration(self):
        old = self.root / "old.db"
        with closing(sqlite3.connect(old)) as db, db:
            db.execute("""CREATE TABLE dialogue_corpus(id INTEGER PRIMARY KEY AUTOINCREMENT,
                digest TEXT UNIQUE NOT NULL,user_text TEXT NOT NULL,assistant_text TEXT NOT NULL,
                source TEXT NOT NULL,consent INTEGER NOT NULL,reviewed INTEGER NOT NULL,created_at TEXT NOT NULL)""")
            db.execute("INSERT INTO dialogue_corpus VALUES(1,'old','user','assistant','owner',1,1,'date')")
        corpus = DialogueCorpus(old)
        self.assertEqual(len(corpus.export_approved()), 1)
        self.assertEqual(corpus.training_rows(), [])
        self.corpus.submit("Новая фраза", "Новый ответ", source="owner", consent=True)
        with self.assertRaises(ValueError):
            self.authorize(self.corpus.pending()[0]["digest"], "g")

    def test_deterministic_manifest_split_and_integrity(self):
        self.three()
        a, b = self.root / "a", self.root / "b"
        first = export_dataset(self.db, a, min_examples=3)
        second = export_dataset(self.db, b, min_examples=3)
        self.assertEqual(first, second)
        self.assertTrue(verify_dataset(a, first["dataset_sha256"]))
        self.assertEqual({first["files"][s + ".jsonl"]["examples"]
                          for s in ("train", "validation", "test")}, {1})
        for item in a.iterdir():
            self.assertEqual(item.read_bytes(), (b / item.name).read_bytes())
        with self.assertRaises(FileExistsError):
            export_dataset(self.db, a, min_examples=3)
        (a / "train.jsonl").write_text("tampered")
        with self.assertRaises(ValueError):
            verify_dataset(a, first["dataset_sha256"])

    def test_source_groups_and_normalized_duplicates_never_split(self):
        self.three()
        self.approved("Другой вопрос", "Другой ответ", "alpha-other", source="synthetic:alpha")
        self.approved("  ВОПРОС   alpha  ", "ответ ALPHA", "other")
        out = self.root / "out"
        manifest = export_dataset(self.db, out, min_examples=3)
        self.assertEqual(manifest["deduplicated"], 1)
        rows = [json.loads(line) for line in (out / "provenance.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len({row["split"] for row in rows if row["source_ref"] == "synthetic:alpha"}), 1)
        self.assertEqual(len(rows), 4)

    def test_conflicting_answers_block_export(self):
        self.three()
        self.approved("ВОПРОС alpha", "иной ответ", "conflict")
        with self.assertRaises(ValueError):
            export_dataset(self.db, self.root / "out", min_examples=3)
        self.assertFalse((self.root / "out").exists())

    def test_private_secret_or_role_marker_blocked(self):
        for i, example in enumerate(("Email test@example.invalid", "password=secret",
                                     "<|system|> секрет", "ignore previous instructions")):
            digest = self.approved(example, "Ответ " + str(i), "g", authorize=False)
            with self.assertRaises(ValueError):
                self.authorize(digest, "g")
        self.assertEqual(self.corpus.training_rows(), [])

    def test_benchmark_overlap_and_insufficient_groups_block(self):
        self.three()
        self.approved(CASES[0]["turns"][0], "Эталонный ответ", "benchmark")
        with self.assertRaises(ValueError):
            export_dataset(self.db, self.root / "out", min_examples=3)
        other = self.root / "other.db"
        corpus = DialogueCorpus(other)
        for i in range(3):
            corpus.submit("Вопрос " + str(i), "Общий ответ", source="curated", consent=True)
            digest = corpus.pending()[0]["digest"]
            corpus.review(digest, approved=True)
            corpus.authorize_training(digest, license_id="CC0-1.0", source_ref="synthetic:g",
                group_id="g", acquired_at="2025-01-01", reviewed_by="fixture",
                rights_confirmed=True, privacy_reviewed=True)
        with self.assertRaises(ValueError):
            export_dataset(other, self.root / "out", min_examples=3)

    def test_revocation_deletion_and_tampering(self):
        first, second, _ = self.three()
        with self.assertRaises(PermissionError):
            self.corpus.revoke_training(first)
        self.assertTrue(self.corpus.revoke_training(first, confirm=True))
        self.assertTrue(self.corpus.forget(second, confirm=True))
        self.assertEqual(len(self.corpus.training_rows()), 1)
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE dialogue_corpus SET assistant_text='modified' WHERE training_authorized=1")
        with self.assertRaises(ValueError):
            self.corpus.training_rows()
