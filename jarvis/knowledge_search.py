"""Read-only, scoped retrieval across existing JARVIS knowledge stores.

Records are evidence or local assertions, not automatically verified facts.
No private journal, conversation history or training corpus is queried.
"""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit


def _connect(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def _columns(db, table):
    # All callers use fixed internal table names, not user input.
    return {row[1] for row in db.execute("PRAGMA table_info(" + table + ")")}


def _words(query):
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        raise ValueError("Invalid query")
    return [word.casefold() for word in query.split() if len(word) >= 3][:8]


def _limit(limit):
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Invalid result limit")
    return limit


def _score(text, words):
    return sum(text.casefold().count(word) for word in words)


def _public_url(url):
    try:
        p = urlsplit(url)
        return (p.scheme == "https" and p.hostname == "docs.python.org"
                and p.port in (None, 443) and not p.username and not p.password
                and not p.fragment and not p.query)
    except (ValueError, TypeError):
        return False


def search(db_path, query, limit=5):
    """Existing document API, with explicit provenance and integrity state."""
    words = _words(query)
    limit = _limit(limit)
    if not words:
        return []
    with closing(_connect(db_path)) as db:
        if not _columns(db, "learning_events"):
            return []
        rows = db.execute("""SELECT id,title,evidence,recorded_at
            FROM learning_events WHERE kind='official_doc' AND status='collected'
            ORDER BY id DESC LIMIT 500""").fetchall()
    matches = []
    seen_urls = set()
    for event_id, title, raw, recorded_at in rows:
        try:
            evidence = json.loads(raw)
            excerpt, url = evidence["excerpt"], evidence["url"]
            if evidence.get("scope") != "unreviewed_document_excerpt":
                continue
            if (not isinstance(excerpt, str) or not 1 <= len(excerpt) <= 1500
                    or not isinstance(title, str) or not isinstance(url, str)
                    or not _public_url(url)):
                continue
            digest = hashlib.sha256(excerpt.encode("utf-8")).hexdigest()
            declared = evidence.get("sha256")
            if declared is not None and declared != digest:
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)
            score = _score(title + " " + excerpt, words)
            if score:
                matches.append({"id": event_id, "title": title, "excerpt": excerpt,
                                "source_url": url, "recorded_at": recorded_at,
                                "status": "collected", "score": score,
                                "origin": "official_document_excerpt",
                                "review_status": "unreviewed",
                                "integrity": "checksum_matched" if declared else "legacy_no_checksum",
                                "sha256": digest, "training_eligible": False})
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
    matches.sort(key=lambda item: (-item["score"], -item["id"]))
    return matches[:limit]


class KnowledgeAccess:
    """One read interface over separate existing stores; no copying or auto-import."""
    def __init__(self, local_db, *, learning_db=None):
        self.local_db = local_db
        self.learning_db = learning_db

    def search_project(self, project, query, limit=5):
        if not isinstance(project, str) or not project.strip() or len(project) > 500:
            raise ValueError("Explicit project required")
        project = project.strip()
        words, limit = _words(query), _limit(limit)
        if not words:
            return []
        hits = []
        def add(kind, id_, label, value, origin, date):
            if not isinstance(value, str) or not isinstance(label, str):
                return
            score = _score(label + " " + value, words)
            if not score:
                return
            if origin not in ("explicit_user_command", "local_record"):
                origin = "legacy_unknown"
            hits.append({"store": kind, "id": id_, "label": label, "text": value,
                         "origin": origin, "recorded_at": date,
                         "review_status": "local_assertion", "training_eligible": False,
                         "score": score})
            # Bound memory even when iterating an old large store.
            hits.sort(key=lambda item: (-item["score"], item["store"], -item["id"]))
            del hits[limit:]
        with closing(_connect(self.local_db)) as db:
            db.execute("BEGIN")
            brain_scopes = {project}
            if _columns(db, "projects"):
                all_projects = list(db.execute("SELECT id,name FROM projects"))
                matches = [(id_, name) for id_, name in all_projects
                           if id_ == project or name.casefold() == project.casefold()]
                if len(matches) > 1:
                    raise ValueError("Ambiguous project")
                if matches:
                    id_, name = matches[0]
                    if sum(n.casefold() == name.casefold() for _, n in all_projects) != 1:
                        raise ValueError("Ambiguous legacy project name")
                    project = name
                    brain_scopes = {id_, name}
            columns = _columns(db, "remembered_facts")
            if columns:
                origin = "origin" if "origin" in columns else "'legacy_unknown'"
                date = "recorded_at" if "recorded_at" in columns else "NULL"
                for id_, scope, value, provenance, timestamp in db.execute(
                        f"SELECT id,project,fact,{origin},{date} FROM remembered_facts"):
                    # Match the existing FactStore case-insensitive project semantics.
                    if isinstance(scope, str) and scope.casefold() == project.casefold():
                        add("remembered_facts", id_, "", value, provenance, timestamp)
            columns = _columns(db, "brain_facts")
            if columns:
                origin = "origin" if "origin" in columns else "'legacy_unknown'"
                scopes = sorted(brain_scopes)
                if len(scopes) == 1:
                    scopes.append(scopes[0])
                for id_, label, value, provenance, timestamp in db.execute(
                        f"SELECT id,fact_key,fact_value,{origin},updated_at FROM brain_facts WHERE scope IN (?,?)", scopes):
                    # Registered UUID plus exact legacy name; never guess ambiguous names.
                    add("brain_facts", id_, label, value, provenance, timestamp)
        return hits

    def search_documents(self, query, limit=5):
        if self.learning_db is None:
            raise ValueError("Learning database is not configured")
        return search(self.learning_db, query, limit)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--db", default="/var/lib/jarvis/learning.db")
    p.add_argument("--limit", type=int, default=5)
    args = p.parse_args()
    print(json.dumps({"query": args.query, "results": search(args.db, args.query, args.limit)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
