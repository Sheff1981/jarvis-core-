from contextlib import closing
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jarvis.release_delivery import (
    LAPTOP_ROOT, SERVER_MODULES, RehearsalStore, build_package,
    verify_package, rehearse_checkout,
)


class ReleaseDeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.repo = cls.root / "repo"
        cls.repo.mkdir()
        def git(*args):
            return subprocess.check_output(["git", "-C", str(cls.repo), *args],
                                           stderr=subprocess.STDOUT).decode().strip()
        git("init")
        git("config", "user.email", "test@example.invalid")
        git("config", "user.name", "Test")
        for path in LAPTOP_ROOT | SERVER_MODULES | {"jarvis/assistant.py", "data/private.db", ".env", "models/weights.bin"}:
            file = cls.repo / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"VALUE = 1\n")
        git("add", ".")
        git("commit", "-m", "first")
        cls.first = git("rev-parse", "HEAD")
        (cls.repo / "jarvis/learning.py").write_bytes(b"VALUE = 2\n")
        git("add", "jarvis/learning.py")
        git("commit", "-m", "second")
        cls.second = git("rev-parse", "HEAD")
        (cls.repo / "voice_chat.py").write_bytes(b"DIRTY = 3\n")
        cls.packages = {}
        for target in ("laptop", "server"):
            for revision in (cls.first, cls.second):
                destination = cls.root / (target + revision)
                receipt = build_package(cls.repo, revision, target, destination)
                cls.packages[target, revision] = (destination, receipt)

    def setUp(self):
        self.temp_test = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_test.cleanup)
        self.root_test = Path(self.temp_test.name)
        self.store = RehearsalStore.create(self.root_test / "store", "laptop")
        self.p1, self.r1 = self.packages["laptop", self.first]
        self.p2, self.r2 = self.packages["laptop", self.second]

    def activate_both(self):
        self.store.stage(self.p1, self.r1)
        self.store.stage(self.p2, self.r2)
        self.store.activate(self.r1, expected_current=None)
        self.store.activate(self.r2, expected_current=self.r1)

    def test_exact_commit_and_private_exclusions(self):
        manifest = verify_package(self.p1, "laptop", **self.r1)
        self.assertEqual((self.p1 / "voice_chat.py").read_bytes(), b"VALUE = 1\n")
        for path in ("data/private.db", ".env", "models/weights.bin"):
            self.assertNotIn(path, manifest["files"])
        p, r = self.packages["server", self.first]
        self.assertEqual(set(verify_package(p, "server", **r)["files"]), SERVER_MODULES)

    def test_reopen_rollback_and_private_db(self):
        db = self.root_test / "private.sqlite"
        with closing(sqlite3.connect(db)) as connection, connection:
            connection.execute("CREATE TABLE notes (value TEXT)")
            connection.execute("INSERT INTO notes VALUES ('synthetic')")
        before = db.read_bytes()
        self.activate_both()
        reopened = RehearsalStore(self.store.root, "laptop")
        self.assertEqual(reopened.state()["active"], self.r2)
        self.assertEqual(reopened.rollback(expected_current=self.r2)["active"], self.r1)
        self.assertEqual(db.read_bytes(), before)

    def test_corruption_and_extra_files(self):
        for fault in ("manifest", "content", "extra", "missing"):
            with self.subTest(fault=fault):
                package = self.root_test / fault
                shutil.copytree(self.p1, package)
                if fault == "manifest":
                    (package / "manifest.json").write_text("{}")
                elif fault == "content":
                    (package / "voice_chat.py").write_text("WRONG = 1")
                elif fault == "extra":
                    (package / "private.db").write_text("synthetic")
                else:
                    (package / "voice_chat.py").unlink()
                with self.assertRaises(ValueError):
                    self.store.stage(package, self.r1)
        self.assertIsNone(self.store.state()["active"])

    def test_wrong_profile_and_unpinned_revision(self):
        p, r = self.packages["server", self.first]
        with self.assertRaises(ValueError):
            self.store.stage(p, r)
        with self.assertRaises(ValueError):
            build_package(self.repo, "HEAD", "laptop", self.root_test / "invalid")
        with self.assertRaises(FileExistsError):
            build_package(self.repo, self.first, "laptop", self.store.root)

    def test_compare_and_swap_idempotence_and_lock(self):
        self.store.stage(self.p1, self.r1)
        self.store.stage(self.p1, self.r1)
        self.store.activate(self.r1, expected_current=None)
        self.assertIsNone(self.store.activate(self.r1, expected_current=self.r1)["previous"])
        with self.assertRaises(ValueError):
            self.store.activate(self.r1, expected_current=None)
        with self.assertRaises(ValueError):
            self.store.rollback(expected_current=self.r1)
        (self.store.root / ".update-lock").mkdir()
        with self.assertRaises(FileExistsError):
            self.store.stage(self.p2, self.r2)

    def test_failed_pointer_write_preserves_previous(self):
        self.store.stage(self.p1, self.r1)
        self.store.stage(self.p2, self.r2)
        self.store.activate(self.r1, expected_current=None)
        before = self.store.state()
        with patch("jarvis.release_delivery.os.replace", side_effect=OSError("synthetic")):
            with self.assertRaises(OSError):
                self.store.activate(self.r2, expected_current=self.r1)
        self.assertEqual(self.store.state(), before)
        self.assertFalse(list(self.store.root.glob(".state-*")))

    def test_corrupt_previous_blocks_rollback(self):
        self.activate_both()
        (self.store.releases / self.first / "voice_chat.py").write_text("BROKEN")
        before = self.store.state()
        with self.assertRaises(ValueError):
            self.store.rollback(expected_current=self.r2)
        self.assertEqual(self.store.state(), before)

    def test_corrupt_active_can_rollback(self):
        self.activate_both()
        (self.store.releases / self.second / "voice_chat.py").write_text("BROKEN")
        self.assertEqual(self.store.rollback(expected_current=self.r2)["active"], self.r1)

    def test_existing_install_not_reused(self):
        with self.assertRaises(FileExistsError):
            RehearsalStore.create(self.store.root, "laptop")

    def test_smoke_both_profiles(self):
        result = rehearse_checkout(self.repo, self.first)
        self.assertFalse(result["live_deployment"])
        self.assertEqual(set(result["targets"]), {"laptop", "server"})
