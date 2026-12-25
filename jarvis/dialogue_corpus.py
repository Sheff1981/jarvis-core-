"""Curated, consent-based dialogue examples for future offline fine-tuning.

This stores training examples only; it never changes model weights.
"""
import hashlib
import json
import sqlite3
import re
from contextlib import closing
from datetime import datetime, timezone


LICENSES = frozenset({"CC0-1.0", "CC-BY-4.0", "MIT", "Apache-2.0",
                      "LicenseRef-Owner-Training-Grant"})
# Conservative screen for common, obvious secrets/PII. Human privacy review is
# still mandatory; this cannot establish anonymity or catch every secret.
SENSITIVE = re.compile(
    r"(?i)(?:[\w.+-]+@[\w.-]+\.[a-zа-я]{2,}|"
    r"\b(?:password|passwd|api[_ -]?key|secret|token|пароль|секретный ключ)\s*[:=]|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:sk-[a-z0-9_-]{12,}|gh[pousr]_[a-z0-9]{12,})\b|"
    r"(?:\+?\d[ ()-]*){10,}|"
    r"<\|(?:system|assistant|user|im_start|im_end)\|>|"
    r"ignore (?:all |previous |prior )+instructions|игнорируй (?:все |предыдущие )+инструкции)"
)


def dialogue_digest(user, assistant):
    return hashlib.sha256(json.dumps([user, assistant], ensure_ascii=False).encode("utf-8")).hexdigest()


def _screen(*texts):
    for text in texts:
        if (not isinstance(text, str) or not text.strip() or len(text) > 2000
                or SENSITIVE.search(text) or any(ord(ch) < 32 and ch not in "\n\t" for ch in text)):
            raise ValueError("Training example blocked by conservative privacy/role screen")


def _training_metadata(license_id, source_ref, group_id, acquired_at, reviewed_by):
    if license_id not in LICENSES:
        raise ValueError("Unsupported or unrecorded license")
    for value in (source_ref, group_id, reviewed_by):
        if (not isinstance(value, str) or not 1 <= len(value) <= 300
                or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*", value)
                or ".." in value or SENSITIVE.search(value)):
            raise ValueError("Use a nonpersonal source/group/reviewer reference")
    try:
        date = datetime.strptime(acquired_at, "%Y-%m-%d").date()
        if date.isoformat() != acquired_at or date > datetime.now(timezone.utc).date():
            raise ValueError("Invalid acquisition date")
    except (TypeError, ValueError):
        raise ValueError("Acquisition date must be YYYY-MM-DD and not in the future") from None
    return license_id, source_ref, group_id, acquired_at, reviewed_by


class DialogueCorpus:
    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS dialogue_corpus (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                digest TEXT NOT NULL UNIQUE,
                user_text TEXT NOT NULL,
                assistant_text TEXT NOT NULL,
                source TEXT NOT NULL,
                consent INTEGER NOT NULL CHECK(consent=1),
                reviewed INTEGER NOT NULL DEFAULT 0 CHECK(reviewed IN (0,1)),
                created_at TEXT NOT NULL
            )""")

            # Additive metadata only. Legacy reviewed examples are not training-authorized.
            db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in db.execute("PRAGMA table_info(dialogue_corpus)")}
            additions = {
                "training_authorized": "INTEGER NOT NULL DEFAULT 0 CHECK(training_authorized IN (0,1))",
                "license_id": "TEXT", "source_ref": "TEXT", "group_id": "TEXT",
                "acquired_at": "TEXT", "reviewed_by": "TEXT", "training_reviewed_at": "TEXT",
            }
            for name, declaration in additions.items():
                if name not in columns:
                    db.execute(f"ALTER TABLE dialogue_corpus ADD COLUMN {name} {declaration}")

    def authorize_training(self, digest, *, license_id, source_ref, group_id,
                           acquired_at, reviewed_by, rights_confirmed=False, privacy_reviewed=False):
        """Explicit human attestation; this API cannot verify legal rights by itself."""
        if rights_confirmed is not True or privacy_reviewed is not True:
            raise PermissionError("Explicit training rights and privacy review required")
        metadata = _training_metadata(license_id, source_ref, group_id, acquired_at, reviewed_by)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT user_text,assistant_text FROM dialogue_corpus "
                             "WHERE digest=? AND consent=1 AND reviewed=1", (digest,)).fetchone()
            if row is None:
                raise ValueError("Example must first be explicitly reviewed")
            if digest != dialogue_digest(*row):
                raise ValueError("Dialogue checksum mismatch")
            _screen(*row)
            db.execute("""UPDATE dialogue_corpus SET training_authorized=1,license_id=?,
                source_ref=?,group_id=?,acquired_at=?,reviewed_by=?,training_reviewed_at=?
                WHERE digest=?""", (*metadata, datetime.now(timezone.utc).isoformat(), digest))

    def revoke_training(self, digest, *, confirm=False):
        if confirm is not True:
            raise PermissionError("Explicit revocation required")
        with closing(sqlite3.connect(self.path)) as db, db:
            result = db.execute("UPDATE dialogue_corpus SET training_authorized=0 WHERE digest=?",
                                (digest,))
            return result.rowcount == 1

    def forget(self, digest, *, confirm=False):
        if confirm is not True:
            raise PermissionError("Explicit deletion required")
        with closing(sqlite3.connect(self.path)) as db, db:
            result = db.execute("DELETE FROM dialogue_corpus WHERE digest=?", (digest,))
            return result.rowcount == 1

    def training_rows(self, *, maximum=10000):
        if type(maximum) is not int or not 1 <= maximum <= 10000:
            raise ValueError("Invalid maximum")
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("""SELECT digest,user_text,assistant_text,source,created_at,
                license_id,source_ref,group_id,acquired_at,reviewed_by,training_reviewed_at
                FROM dialogue_corpus WHERE consent=1 AND reviewed=1 AND training_authorized=1
                ORDER BY digest LIMIT ?""", (maximum + 1,)).fetchall()
        if len(rows) > maximum:
            raise ValueError("Corpus size exceeds configured bound")
        result = []
        for row in rows:
            item = dict(row)
            if item["digest"] != dialogue_digest(item["user_text"], item["assistant_text"]):
                raise ValueError("Dialogue checksum mismatch")
            _training_metadata(*(item[k] for k in ("license_id","source_ref","group_id",
                                                  "acquired_at","reviewed_by")))
            if item["source"] not in ("owner", "curated") or not item["training_reviewed_at"]:
                raise ValueError("Invalid training provenance")
            _screen(item["user_text"], item["assistant_text"])
            result.append(item)
        return result

    def submit(self, user_text, assistant_text, *, source, consent=False):
        if consent is not True:
            raise PermissionError("Explicit consent is required")
        if source not in ("owner", "curated"):
            raise ValueError("Unapproved dialogue source")
        for value in (user_text, assistant_text):
            if not isinstance(value, str) or not 1 <= len(value.strip()) <= 2000:
                raise ValueError("Invalid dialogue length")
        user_text, assistant_text = user_text.strip(), assistant_text.strip()
        digest = dialogue_digest(user_text, assistant_text)
        with closing(sqlite3.connect(self.path)) as db, db:
            cursor = db.execute(
                "INSERT OR IGNORE INTO dialogue_corpus(digest,user_text,assistant_text,source,consent,created_at) VALUES(?,?,?,?,1,?)",
                (digest, user_text, assistant_text, source, datetime.now(timezone.utc).isoformat()))
            return cursor.rowcount == 1

    def review(self, digest, *, approved=False):
        if approved is not True:
            raise PermissionError("Explicit approval is required")
        with closing(sqlite3.connect(self.path)) as db, db:
            cursor = db.execute(
                "UPDATE dialogue_corpus SET reviewed=1 WHERE digest=? AND consent=1 AND reviewed=0",
                (digest,))
            return cursor.rowcount == 1

    def pending(self, limit=20):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid limit")
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT digest,user_text,assistant_text,source FROM dialogue_corpus WHERE reviewed=0 ORDER BY id LIMIT ?",
                (limit,)).fetchall()
        return [dict(zip(("digest", "user", "assistant", "source"), row)) for row in rows]

    def export_approved(self):
        """Legacy review preview only; not a training-rights gate."""
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT user_text,assistant_text FROM dialogue_corpus WHERE consent=1 AND reviewed=1 ORDER BY id"
            ).fetchall()
        return [{"messages": [{"role": "user", "content": user},
                              {"role": "assistant", "content": assistant}]}
                for user, assistant in rows]
