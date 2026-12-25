"""Explicit project facts stored locally in SQLite."""
import sqlite3
from datetime import datetime, timezone


class FactStore:
    def __init__(self, path="jarvis.db"):
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS remembered_facts "
            "(id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT NOT NULL, fact TEXT NOT NULL)"
        )
        self.db.commit()
        # Additive migration: pre-existing facts remain explicitly unattributed.
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(remembered_facts)")}
            if "origin" not in columns:
                self.db.execute("ALTER TABLE remembered_facts ADD COLUMN origin TEXT NOT NULL DEFAULT 'legacy_unknown'")
            if "recorded_at" not in columns:
                self.db.execute("ALTER TABLE remembered_facts ADD COLUMN recorded_at TEXT")

    def remember(self, project, fact, *, origin="local_record"):
        if origin not in ("local_record", "explicit_user_command"):
            raise ValueError("Invalid fact origin")
        project, fact = project.strip(), fact.strip()
        if not project or not fact:
            raise ValueError("Project and fact are required")
        # Preserve the original provenance of duplicate records.
        rows = self.db.execute(
            "SELECT id, project, fact FROM remembered_facts ORDER BY id"
        ).fetchall()
        for fact_id, saved_project, saved_fact in rows:
            if saved_project.casefold() == project.casefold() and saved_fact.casefold() == fact.casefold():
                return fact_id
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO remembered_facts(project, fact, origin, recorded_at) VALUES (?, ?, ?, ?)",
                (project, fact, origin, datetime.now(timezone.utc).isoformat()),
            )
        return cursor.lastrowid

    def list(self, project):
        project = project.strip().casefold()
        rows = self.db.execute(
            "SELECT id, project, fact FROM remembered_facts ORDER BY id DESC"
        ).fetchall()
        return [
            {"id": fact_id, "fact": fact}
            for fact_id, saved_project, fact in rows
            if saved_project.casefold() == project
        ]

    def forget(self, fact_id):
        with self.db:
            cursor = self.db.execute(
                "DELETE FROM remembered_facts WHERE id = ?", (fact_id,)
            )
        return cursor.rowcount > 0

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
