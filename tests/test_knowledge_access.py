import hashlib
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from jarvis.assistant import Assistant
from jarvis.brain import Brain
from jarvis.facts import FactStore
from jarvis.knowledge_search import KnowledgeAccess, search
from jarvis.learning import LearningJournal
from jarvis.private_session_journal import PrivateSessionJournal
from jarvis.projects import Projects


class NoModel:
    def ask(self, prompt):
        raise AssertionError("Local retrieval must not call the model")


class KnowledgeAccessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.local = self.root / "local.db"
        self.learning = self.root / "learning.db"

    def test_legacy_migration_preserves_rows_and_marks_unknown(self):
        with closing(sqlite3.connect(self.local)) as db, db:
            db.execute("CREATE TABLE remembered_facts(id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT NOT NULL, fact TEXT NOT NULL)")
            db.execute("INSERT INTO remembered_facts VALUES(42,'Альфа','старый факт')")
            db.execute("CREATE TABLE brain_facts(id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT NOT NULL, fact_key TEXT NOT NULL, fact_value TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE(scope,fact_key))")
            db.execute("INSERT INTO brain_facts VALUES(19,'Альфа','старый ключ','старый факт','2026-01-01')")
        before = KnowledgeAccess(self.local).search_project("Альфа", "старый")
        facts, brain = FactStore(self.local), Brain(self.local)
        try:
            self.assertEqual(facts.remember("альфа", "старый факт", origin="explicit_user_command"), 42)
            self.assertEqual(brain.recall("Альфа"), {"старый ключ": "старый факт"})
        finally:
            facts.close()
            brain.close()
        self.assertEqual(before, KnowledgeAccess(self.local).search_project("Альфа", "старый"))
        self.assertEqual({row["origin"] for row in before}, {"legacy_unknown"})

    def test_scope_and_private_isolation_and_deletion(self):
        facts, brain = FactStore(self.local), Brain(self.local)
        try:
            first = facts.remember("Альфа", "секретный маркер", origin="explicit_user_command")
            facts.remember("Бета", "секретный чужой")
            brain.remember("Альфа", "ключ", "секретный второй")
            private = PrivateSessionJournal(self.local)
            private.append("session", "user", "секретный приватный", consent=True)
            access = KnowledgeAccess(self.local)
            rows = access.search_project("Альфа", "секретный")
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(not row["training_eligible"] for row in rows))
            self.assertTrue(facts.forget(first))
            with self.assertRaises(PermissionError):
                brain.forget_fact("Альфа", "ключ")
            self.assertTrue(brain.forget_fact("Альфа", "ключ", confirm=True))
            self.assertEqual(access.search_project("Альфа", "секретный"), [])
            self.assertEqual(len(access.search_project("Бета", "секретный")), 1)
        finally:
            facts.close()
            brain.close()

    def test_readonly_no_implicit_database_creation(self):
        with self.assertRaises(sqlite3.Error):
            KnowledgeAccess(self.local).search_project("Альфа", "факт")
        self.assertFalse(self.local.exists())

    def test_document_integrity_and_provenance(self):
        journal = LearningJournal(self.learning)
        for url, digest in (
            ("https://docs.python.org/3/library/a.html", hashlib.sha256(b"SQLite content").hexdigest()),
            ("https://docs.python.org/3/library/b.html", "bad"),
            ("https://example.invalid/other", None),
        ):
            journal.record("official_doc", "SQLite", "collected", {
                "excerpt": "SQLite content", "url": url, "sha256": digest,
                "scope": "unreviewed_document_excerpt"})
        rows = search(self.learning, "SQLite")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["integrity"], "checksum_matched")
        self.assertEqual(rows[0]["review_status"], "unreviewed")
        self.assertFalse(rows[0]["training_eligible"])

    def test_assistant_local_retrieval_after_restart(self):
        assistant = Assistant(self.local, llm=NoModel())
        try:
            assistant.respond("для проекта Альфа запомни, что тестовый маркер")
        finally:
            assistant.close()
        journal = LearningJournal(self.learning)
        journal.record("official_doc", "SQLite", "collected", {
            "excerpt": "SQLite content", "url": "https://docs.python.org/3/library/a.html",
            "scope": "unreviewed_document_excerpt"})
        assistant = Assistant(self.local, llm=NoModel(), learning_db=self.learning)
        try:
            self.assertIn("тестовый маркер", assistant.respond("найди знания проекта Альфа по запросу маркер"))
            self.assertIn("Непроверенные", assistant.respond("найди в базе знаний SQLite"))
            self.assertIn("ничего", assistant.respond("найди знания проекта Бета по запросу маркер"))
        finally:
            assistant.close()

    def test_registered_project_resolves_brain_uuid_and_refuses_ambiguity(self):
        projects = Projects(self.local)
        brain = Brain(self.local)
        try:
            project_id = projects.add("Альфа")
            brain.remember(project_id, "ключ", "проверочный маркер")
            access = KnowledgeAccess(self.local)
            self.assertEqual(len(access.search_project("альфа", "маркер")), 1)
            self.assertEqual(len(access.search_project(project_id, "маркер")), 1)
            projects.add("АЛЬФА")
            with self.assertRaises(ValueError):
                access.search_project("Альфа", "маркер")
        finally:
            brain.close()
            projects.close()
