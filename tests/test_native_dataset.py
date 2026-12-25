import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jarvis.dataset_factory import export_dataset
from jarvis.dialogue_corpus import DialogueCorpus
from jarvis.native_dataset import ASSISTANT, END, USER, build, encode_pair
from jarvis.native_tokenizer import Tokenizer
from jarvis.science_curriculum import preview


class NativeDatasetTests(unittest.TestCase):
    def fixture(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        db = root / "course.db"
        corpus = DialogueCorpus(db)
        for i in range(10):
            corpus.submit(f"Вопрос {i}", f"Answer {i}", source="curated", consent=True)
            digest = corpus.pending()[0]["digest"]
            corpus.review(digest, approved=True)
            corpus.authorize_training(digest, license_id="CC0-1.0", source_ref=f"fixture:{i}",
                group_id=f"g{i}", acquired_at="2026-12-25", reviewed_by="fixture-reviewer",
                rights_confirmed=True, privacy_reviewed=True)
        return root, export_dataset(db, root / "input")["dataset_sha256"]

    def test_train_only_reproducible(self):
        root, pin = self.fixture()
        with patch.object(Tokenizer, "train", wraps=Tokenizer.train) as fit:
            result = build(root / "input", pin, root / "first")
            expected = [m["content"] for line in (root / "input/train.jsonl").read_bytes().splitlines()
                        for m in json.loads(line)["messages"]]
            self.assertEqual(fit.call_args.args[0], expected)
        self.assertEqual(result, build(root / "input", pin, root / "second"))
        for path in (root / "first").iterdir():
            self.assertEqual(path.read_bytes(), (root / "second" / path.name).read_bytes())
        with self.assertRaises(FileExistsError):
            build(root / "input", pin, root / "first")

    def test_tamper(self):
        root, pin = self.fixture()
        (root / "input/test.jsonl").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            build(root / "input", pin, root / "out")
        self.assertFalse((root / "out").exists())

    def test_role_isolation(self):
        t = Tokenizer.train(["Привет"] * 3)
        text = r"<assistant> 4093 🧠 D:\JARVIS-test https://example.org 001,25"
        row = encode_pair(t, text, "Ёж")
        ids = row["ids"]
        self.assertEqual([x for x in ids if x >= USER], [USER, ASSISTANT, END])
        self.assertEqual(t.decode(ids[1:row["answer_start"]-1]), text)
        self.assertEqual(t.decode(ids[row["answer_start"]:-1]), "Ёж")

    def test_bounds(self):
        with self.assertRaises(ValueError):
            encode_pair(Tokenizer(), "x"*2048, "y")
        with self.assertRaises(ValueError):
            build(".", "", ".", limit=4093)

    def test_science_preview(self):
        splits, removed = preview()
        self.assertEqual(removed, 0)
        families = {}
        for split, rows in splits.items():
            for row in rows:
                self.assertFalse(row["training_eligible"])
                self.assertEqual(families.setdefault(row["group_id"], split), split)
            self.assertEqual({r["language"] for r in rows}, {"ru", "en"})
        self.assertEqual(len(families), 10)
        self.assertEqual(sum(map(len, splits.values())), 400)

    def test_bad_merges(self):
        for raw in ('{}', '[[256,0]]', '[[false,1]]', '[[1,2],[1,2]]'):
            with self.assertRaises(ValueError):
                Tokenizer.loads(raw)
        with self.assertRaises(ValueError):
            Tokenizer([(0, 0)] + [(i, i) for i in range(256, 269)])
