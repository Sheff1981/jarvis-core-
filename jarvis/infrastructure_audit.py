"""Offline, read-only N1 inventory and explicit SQLite recovery rehearsal.

This inventories supplied files, not running systemd services or a remote VPS.
No downloads, commands, model loading, training, or database migrations.
Reports contain hashes and aggregate counts, never database records or unit text.
"""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import sqlite3
import tempfile

from jarvis.system_metrics import snapshot

MIB = 1024 * 1024
UNITS = ("jarvis-collector", "jarvis-learning")
TABLES = {
    "learning_events": "status",
    "learning_goals": "status",
    "academy_sources": "reviewed",
    "learning_research_attempts": "outcome",
}
STATUSES = {
    "learning_events": ("collected", "verified", "failed"),
    "learning_goals": ("queued", "active", "paused"),
    "academy_sources": (0, 1),
    "learning_research_attempts": ("pending_review", "error", "no_approved_source", "reviewed"),
}
DIGEST = re.compile(r"[0-9a-f]{64}")


def _relative(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("Expected relative portable path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in ("", ".", "..") for p in value.split("/")):
        raise ValueError("Unsafe path")
    return path


def _inside(root, value):
    relative = _relative(value)
    path = root.joinpath(*relative.parts)
    # Never follow symlinks, including links inside the root.
    if any(p.is_symlink() for p in (path, *path.parents) if p != root and root in p.parents):
        raise ValueError("Linked paths are not accepted")
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Path leaves audit root")
    return resolved


def validate_config(raw):
    keys = {"schema", "database", "units", "requirements", "artifacts", "minimum"}
    if not isinstance(raw, dict) or set(raw) != keys or type(raw["schema"]) is not int or raw["schema"] != 1:
        raise ValueError("Invalid inventory schema")
    _relative(raw["database"])
    _relative(raw["requirements"])
    units = raw["units"]
    if not isinstance(units, dict) or set(units) != set(UNITS):
        raise ValueError("Both existing service files must be specified")
    for path in units.values():
        _relative(path)
    minimum = raw["minimum"]
    if (not isinstance(minimum, dict) or set(minimum) != {"cpu_count", "ram_available_mib", "disk_free_mib"}
            or any(type(v) is not int or v <= 0 for v in minimum.values())):
        raise ValueError("Invalid resource limits")
    artifacts = raw["artifacts"]
    if not isinstance(artifacts, dict) or len(artifacts) > 1000:
        raise ValueError("Invalid artifact manifest")
    for path, digest in artifacts.items():
        _relative(path)
        if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
            raise ValueError("Invalid SHA-256")
    paths = [raw["database"], raw["requirements"], *units.values(), *artifacts]
    if len(set(p.casefold() for p in paths)) != len(paths):
        raise ValueError("Inventory paths must be distinct")
    return raw


def _sha(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Expected regular file")
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(MIB), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("File changed during audit")
    return digest.hexdigest()


def _readonly(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("SQLite source must be an existing regular file")
    with path.open("rb") as stream:
        if stream.read(16) != b"SQLite format 3\x00":
            raise sqlite3.DatabaseError("Invalid SQLite file header")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)


def _integrity(db):
    if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        raise ValueError("SQLite integrity check failed")


def inspect_learning_db(path):
    with closing(_readonly(path)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        _integrity(db)
        names = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        result = {}
        for table, field in TABLES.items():
            if table not in names:
                result[table] = {"status": "missing"}
                continue
            columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
            if field not in columns:
                result[table] = {"status": "schema_mismatch"}
                continue
            counts = {str(v): 0 for v in STATUSES[table]}
            unknown = 0
            for value, count in db.execute(f"SELECT {field}, COUNT(*) FROM {table} GROUP BY {field}"):
                if value in STATUSES[table]:
                    counts[str(value)] += count
                else:
                    unknown += count
            result[table] = {"status": "ok" if not unknown else "unexpected_status",
                             "counts": counts, "unknown": unknown}
        db.rollback()
    return result


def audit(root, config, *, metrics=None, disk_usage=shutil.disk_usage):
    """Report observed facts and explicit blockers. Never certify deployment."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Audit root must be a directory")
    config = validate_config(config)
    resources = (metrics or (lambda: snapshot(probe_ollama=False)))()
    disk = disk_usage(root)
    observed = {"cpu_count": resources.get("cpu_count"),
                "ram_available_mib": (resources["ram_available_bytes"] // MIB
                                      if type(resources.get("ram_available_bytes")) is int else None),
                "disk_free_mib": disk.free // MIB}
    checks = {}
    for key, threshold in config["minimum"].items():
        value = observed[key]
        checks[key] = "unknown" if type(value) is not int or value < 0 else (
            "ok" if value >= threshold else "insufficient")

    def inspect_file(value, expected=None):
        try:
            path = _inside(root, value)
            digest = _sha(path)
            return {"status": "ok" if expected is None or expected == digest else "hash_mismatch",
                    "sha256": digest, "bytes": path.stat().st_size}
        except (OSError, ValueError):
            return {"status": "missing_or_unreadable"}

    units = {name: inspect_file(value) for name, value in config["units"].items()}
    dependencies = inspect_file(config["requirements"])
    artifacts = {name: inspect_file(name, digest) for name, digest in config["artifacts"].items()}
    try:
        database = {"status": "ok", "tables": inspect_learning_db(_inside(root, config["database"]))}
        if any(t["status"] != "ok" for t in database["tables"].values()):
            database["status"] = "incomplete"
    except (OSError, ValueError, sqlite3.Error):
        database = {"status": "missing_or_invalid"}

    passed = all(x == "ok" for x in checks.values()) and all(
        x["status"] == "ok" for x in [*units.values(), dependencies, *artifacts.values(), database])
    return {"schema": 1, "scope": "local_files_only", "platform": resources.get("platform"),
            "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
            "resources": observed, "limits": config["minimum"], "resource_checks": checks,
            "units": units, "requirements": dependencies, "artifacts": artifacts,
            "database": database, "inventory_passed": passed,
            "service_runtime": "not_checked", "dependency_installation": "not_checked",
            "training_readiness": "not_checked", "remote_acceptance": False}


def _publish_new(destination, writer):
    """Write and validate a private temporary file, then publish without overwrite.

    Hard-link publication is atomic on supported local filesystems. Unsupported
    volumes fail closed; no fallback to replacing an existing target.
    """
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Destination already exists")
    if not destination.parent.is_dir():
        raise ValueError("Destination directory must already exist")
    fd, filename = tempfile.mkstemp(prefix=".jarvis-n1-", dir=destination.parent)
    os.close(fd)
    temporary = Path(filename)
    try:
        writer(temporary)
        digest = _sha(temporary)
        with temporary.open("rb+") as stream:
            os.fsync(stream.fileno())
        os.link(temporary, destination)
        return {"sha256": digest, "bytes": temporary.stat().st_size}
    finally:
        temporary.unlink(missing_ok=True)


def snapshot_database(source, destination):
    """Use SQLite's online backup API (includes committed WAL data)."""
    def write(target):
        with closing(_readonly(source)) as db, closing(sqlite3.connect(target)) as backup:
            db.backup(backup)
            _integrity(backup)
    return _publish_new(destination, write)


def restore_database(snapshot_path, destination, expected_sha256):
    """Restore a verified standalone snapshot to a NEW database only."""
    if not isinstance(expected_sha256, str) or not DIGEST.fullmatch(expected_sha256):
        raise ValueError("Expected SHA-256 is required")

    def write(target):
        source = Path(snapshot_path)
        if source.is_symlink() or not source.is_file():
            raise ValueError("Expected snapshot file")
        shutil.copyfile(source, target)
        if _sha(target) != expected_sha256:
            raise ValueError("Snapshot hash mismatch")
        with closing(_readonly(target)) as db:
            _integrity(db)
    return _publish_new(destination, write)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("audit")
    scan.add_argument("--root", required=True)
    scan.add_argument("--config", required=True)
    backup = commands.add_parser("snapshot")
    backup.add_argument("source")
    backup.add_argument("destination")
    restore = commands.add_parser("restore")
    restore.add_argument("source")
    restore.add_argument("destination")
    restore.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            with open(args.config, encoding="utf-8") as file:
                raw = file.read(MIB + 1)
            if len(raw) > MIB:
                raise ValueError("Inventory configuration too large")
            result = audit(args.root, json.loads(raw))
        elif args.command == "snapshot":
            result = snapshot_database(args.source, args.destination)
        else:
            result = restore_database(args.source, args.destination, args.sha256)
    except (OSError, ValueError, sqlite3.Error):
        print(json.dumps({"status": "error", "command": args.command}))
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("inventory_passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
