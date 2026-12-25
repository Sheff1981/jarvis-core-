import copy
from contextlib import closing, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from jarvis import infrastructure_audit as n1
from jarvis.learning import LearningJournal
from jarvis.learning_director import LearningDirector
from jarvis.learning_audit import LearningAudit
from jarvis.academy import Academy
from jarvis.system_metrics import snapshot


class InfrastructureAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = self.root / "learning.db"
        LearningJournal(self.db).record("rss", "PRIVATE TEST CONTENT", "collected")
        for cls in (LearningDirector, LearningAudit, Academy):
            obj = cls(str(self.db))
            obj.close()
        for name in n1.UNITS:
            (self.root / (name + ".service")).write_text("[Service]\nEnvironment=SECRET=fixture\n",
                                                         encoding="utf-8")
        (self.root / "requirements.txt").write_text("fixture>=1\n", encoding="utf-8")
        (self.root / "weights.bin").write_bytes(b"synthetic fixture")
        self.config = {
            "schema": 1, "database": "learning.db",
            "units": {name: name + ".service" for name in n1.UNITS},
            "requirements": "requirements.txt",
            "artifacts": {"weights.bin": hashlib.sha256(b"synthetic fixture").hexdigest()},
            "minimum": {"cpu_count": 1, "ram_available_mib": 100, "disk_free_mib": 100},
        }

    def scan(self, config=None, ram=512):
        return n1.audit(self.root, self.config if config is None else config,
                        metrics=lambda: {"platform": "fixture", "cpu_count": 1,
                                         "ram_available_bytes": ram * n1.MIB if ram is not None else None},
                        disk_usage=lambda _: SimpleNamespace(free=1024*n1.MIB))

    def test_inventory_and_no_sensitive_contents(self):
        report = self.scan()
        self.assertTrue(report["inventory_passed"])
        self.assertFalse(report["remote_acceptance"])
        self.assertEqual(report["service_runtime"], "not_checked")
        self.assertEqual(report["training_readiness"], "not_checked")
        self.assertEqual(report["database"]["tables"]["learning_events"]["counts"]["collected"], 1)
        self.assertNotIn("PRIVATE TEST CONTENT", json.dumps(report))
        self.assertNotIn("SECRET", json.dumps(report))

    def test_no_network_probe(self):
        with patch("jarvis.system_metrics.urllib.request.urlopen", side_effect=AssertionError("network")):
            self.assertEqual(snapshot(probe_ollama=False)["ollama"], "not_checked")

    def test_insufficient_or_unknown_resources(self):
        self.assertEqual(self.scan(ram=1)["resource_checks"]["ram_available_mib"], "insufficient")
        self.assertEqual(self.scan(ram=None)["resource_checks"]["ram_available_mib"], "unknown")
        self.assertFalse(self.scan(ram=None)["inventory_passed"])

    def test_changed_artifact(self):
        (self.root / "weights.bin").write_bytes(b"changed")
        report = self.scan()
        self.assertEqual(report["artifacts"]["weights.bin"]["status"], "hash_mismatch")
        self.assertFalse(report["inventory_passed"])

    def test_missing_unit(self):
        (self.root / "jarvis-learning.service").unlink()
        self.assertFalse(self.scan()["inventory_passed"])

    def test_missing_database_does_not_create(self):
        self.db.unlink()
        self.assertFalse(self.scan()["inventory_passed"])
        self.assertFalse(self.db.exists())

    def test_corrupt_database(self):
        self.db.write_bytes(b"not sqlite")
        self.assertEqual(self.scan()["database"]["status"], "missing_or_invalid")

    def test_missing_table_not_migrated(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DROP TABLE learning_goals")
        result = self.scan()
        self.assertEqual(result["database"]["tables"]["learning_goals"]["status"], "missing")
        self.assertFalse(result["inventory_passed"])
        with closing(sqlite3.connect(self.db)) as db:
            self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='learning_goals'").fetchone())

    def test_unknown_status_redacted(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE learning_events SET status='SECRET-STATUS'")
        result = self.scan()
        self.assertFalse(result["inventory_passed"])
        self.assertNotIn("SECRET-STATUS", json.dumps(result))

    def test_reject_unsafe_config(self):
        for value in ("../outside", "/absolute", "C:/file", "a\\b", "a/../b", "a//b"):
            config = copy.deepcopy(self.config)
            config["database"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.scan(config)
        config = copy.deepcopy(self.config)
        config["minimum"]["cpu_count"] = True
        with self.assertRaises(ValueError):
            self.scan(config)

    def test_reject_duplicate_paths_and_bad_hash(self):
        config = copy.deepcopy(self.config)
        config["requirements"] = config["database"]
        with self.assertRaises(ValueError):
            self.scan(config)
        config = copy.deepcopy(self.config)
        config["artifacts"]["weights.bin"] = "bad"
        with self.assertRaises(ValueError):
            self.scan(config)

    def test_audit_does_not_modify_database(self):
        before = self.db.read_bytes()
        self.scan()
        self.assertEqual(before, self.db.read_bytes())

    def test_backup_restore_with_committed_wal(self):
        backup = self.root / "snapshot.db"
        restored = self.root / "restored.db"
        with closing(sqlite3.connect(self.db)) as original:
            original.execute("PRAGMA journal_mode=WAL")
            original.execute("INSERT INTO learning_events VALUES(NULL,'date','rss','second','collected','{}')")
            original.commit()
            receipt = n1.snapshot_database(self.db, backup)
        self.assertEqual(n1.restore_database(backup, restored, receipt["sha256"]), receipt)
        with closing(sqlite3.connect(restored)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM learning_events").fetchone()[0], 2)

    def test_existing_destination_rejected_unchanged(self):
        initial = self.db.read_bytes()
        with self.assertRaises(FileExistsError):
            n1.snapshot_database(self.db, self.db)
        self.assertEqual(initial, self.db.read_bytes())

    def test_tamper_restore_rejected_without_target(self):
        backup = self.root / "backup.db"
        receipt = n1.snapshot_database(self.db, backup)
        backup.write_bytes(b"tampered")
        target = self.root / "restore.db"
        with self.assertRaises(ValueError):
            n1.restore_database(backup, target, receipt["sha256"])
        self.assertFalse(target.exists())
        self.assertFalse(list(self.root.glob(".jarvis-n1-*")))

    def test_corrupt_snapshot_rejected_even_with_matching_hash(self):
        bad = self.root / "bad.db"
        bad.write_bytes(b"bad")
        target = self.root / "target.db"
        with self.assertRaises(sqlite3.Error):
            n1.restore_database(bad, target, hashlib.sha256(b"bad").hexdigest())
        self.assertFalse(target.exists())

    def test_empty_snapshot_rejected(self):
        source = self.root / "empty.db"
        source.touch()
        target = self.root / "target.db"
        with self.assertRaises(sqlite3.DatabaseError):
            n1.snapshot_database(source, target)
        self.assertFalse(target.exists())

    def test_restore_refuses_existing_destination(self):
        backup = self.root / "backup.db"
        receipt = n1.snapshot_database(self.db, backup)
        original = self.db.read_bytes()
        with self.assertRaises(FileExistsError):
            n1.restore_database(backup, self.db, receipt["sha256"])
        self.assertEqual(original, self.db.read_bytes())

    def test_missing_source_not_created_and_no_temp(self):
        source = self.root / "missing.db"
        with self.assertRaises(ValueError):
            n1.snapshot_database(source, self.root / "target.db")
        self.assertFalse(source.exists())
        self.assertFalse(list(self.root.glob(".jarvis-n1-*")))

    def test_cli_exit_codes(self):
        config = self.root / "config.json"
        config.write_text(json.dumps(self.config), encoding="utf-8")
        with patch.object(n1, "snapshot", return_value={"cpu_count":1,"ram_available_bytes":512*n1.MIB}), redirect_stdout(io.StringIO()) as out:
            result = n1.main(["audit", "--root", str(self.root), "--config", str(config)])
        self.assertEqual(result, 0)
        self.assertTrue(json.loads(out.getvalue())["inventory_passed"])
        config.write_text("{}", encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(n1.main(["audit", "--root", str(self.root), "--config", str(config)]), 2)


if __name__ == "__main__":
    unittest.main()
