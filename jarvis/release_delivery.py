"""Offline release rehearsal. No network, installation, service execution or live DB writes."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

REV = re.compile(r"[0-9a-f]{40}")
SHA = re.compile(r"[0-9a-f]{64}")
MODULE = re.compile(r"jarvis/[a-z_][a-z0-9_]*\.py")
MANIFEST = "manifest.json"
MAX_FILE = 8 * 1024 * 1024
MAX_TOTAL = 64 * 1024 * 1024
LAPTOP_ROOT = frozenset({
    "ai_chat.py", "chat.py", "dashboard_cli.py", "dialogue_cli.py",
    "jarvis_launcher.py", "jarvis_voice_enroll.py", "main.py",
    "projects_cli.py", "streaming_cli.py", "voice_chat.py", "wake_cli.py",
    "requirements.txt", "requirements-speech.txt", "requirements-tray.txt",
    "requirements-voice.txt", "jarvis/avatar3d.js", "jarvis/dashboard.html",
    "jarvis/dashboard.js",
})
SERVER_MODULES = frozenset("jarvis/" + name + ".py" for name in (
    "__init__", "academy", "autonomous_learning", "infrastructure_audit",
    "dataset_factory", "dialogue_benchmark", "dialogue_corpus", "dialogue_export", "knowledge_search",
    "learning", "learning_audit", "learning_collector", "learning_director",
    "learning_docs", "learning_evidence", "learning_extractor", "learning_filter",
    "learning_tags", "learning_verifier", "learning_worker", "practice_verifier",
    "research_agent", "security_lab", "system_metrics",
    "programming_curriculum", "python_practice_runner",
))


def _required(target):
    if target == "server":
        return SERVER_MODULES
    if target == "laptop":
        return LAPTOP_ROOT | {"jarvis/__init__.py", "jarvis/assistant.py"}
    raise ValueError("Unknown delivery target")


def _permitted(target, path):
    return path in _required(target) or (target == "laptop" and MODULE.fullmatch(path) is not None)


def _hex(value, pattern):
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise ValueError("Invalid pinned digest")
    return value


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("utf-8")


def _link(path):
    info = path.lstat()
    return path.is_symlink() or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _safe_file(root, name):
    path = root.joinpath(*name.split("/"))
    for entry in (path, *path.parents):
        if entry == root:
            break
        if _link(entry):
            raise ValueError("Linked release paths are forbidden")
    if not path.is_file():
        raise ValueError("Expected regular release file")
    return path


def _read(path):
    if _link(path) or not path.is_file() or path.stat().st_size > MAX_FILE:
        raise ValueError("Invalid release file")
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise ValueError("Oversized release file")
    return data


def _git(repo, *args):
    return subprocess.run(["git", "--no-replace-objects", "-C", str(repo), *args],
                          check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=30).stdout


def build_package(repo, revision, target, destination):
    """Export allowlisted tracked blobs from a pinned Git commit, not the worktree.

    CI approval and authenticity of the commit/digest are external to this tool.
    """
    _hex(revision, REV)
    required = _required(target)
    repo = Path(repo).resolve(strict=True)
    actual = _git(repo, "rev-parse", "--verify", revision + "^{commit}").decode().strip()
    if actual != revision:
        raise ValueError("Expected exact commit")
    rows = _git(repo, "ls-tree", "-r", "-z", revision).split(b"\0")
    selected = {}
    for row in rows:
        if not row:
            continue
        metadata, raw_path = row.split(b"\t", 1)
        try:
            path = raw_path.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if not _permitted(target, path):
            continue
        mode, kind, oid = metadata.decode("ascii").split()
        if mode not in ("100644", "100755") or kind != "blob":
            raise ValueError("Only ordinary tracked files may be delivered")
        _hex(oid, REV)
        selected[path] = oid
    if not required.issubset(selected):
        raise ValueError("Required release files missing")
    destination = Path(destination)
    destination.mkdir()  # exclusive; never reuse an existing output
    try:
        index = {}
        total = 0
        for path, oid in sorted(selected.items()):
            size = int(_git(repo, "cat-file", "-s", oid))
            total += size
            if size > MAX_FILE or total > MAX_TOTAL:
                raise ValueError("Release size limit exceeded")
            data = _git(repo, "cat-file", "blob", oid)
            if len(data) != size:
                raise ValueError("Git blob length mismatch")
            output = destination / path
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
            index[path] = {"sha256": _digest(data), "bytes": size}
        manifest = {"schema": 1, "revision": revision, "target": target, "files": index}
        payload = _json(manifest)
        (destination / MANIFEST).write_bytes(payload)
        digest = _digest(payload)
        verify_package(destination, target, revision, digest)
        return {"revision": revision, "manifest_sha256": digest}
    except BaseException:
        shutil.rmtree(destination)
        raise


def verify_package(package, target, revision, manifest_sha256):
    """Verify exact contents and compile Python without executing imported code."""
    _hex(revision, REV)
    _hex(manifest_sha256, SHA)
    required = _required(target)
    root = Path(package)
    if _link(root) or not root.is_dir():
        raise ValueError("Invalid release directory")
    payload = _read(root / MANIFEST)
    if _digest(payload) != manifest_sha256:
        raise ValueError("Manifest hash mismatch")
    manifest = json.loads(payload)
    if (not isinstance(manifest, dict) or set(manifest) != {"schema", "revision", "target", "files"}
            or type(manifest["schema"]) is not int or manifest["schema"] != 1
            or manifest["revision"] != revision or manifest["target"] != target):
        raise ValueError("Manifest identity mismatch")
    files = manifest["files"]
    if not isinstance(files, dict) or not required.issubset(files) or len(files) > 1024:
        raise ValueError("Incomplete manifest")
    if not all(_permitted(target, path) for path in files):
        raise ValueError("Unexpected release path")
    allowed_dirs = {"jarvis"}
    actual_files = set()
    for directory, dirs, names in os.walk(root, followlinks=False):
        for name in dirs:
            path = Path(directory) / name
            if _link(path) or path.relative_to(root).as_posix() not in allowed_dirs:
                raise ValueError("Unexpected release directory")
        for name in names:
            path = Path(directory) / name
            if _link(path):
                raise ValueError("Linked release file")
            actual_files.add(path.relative_to(root).as_posix())
    if actual_files != set(files) | {MANIFEST}:
        raise ValueError("Unexpected or missing release files")
    total = 0
    for name, metadata in files.items():
        if not isinstance(metadata, dict) or set(metadata) != {"sha256", "bytes"}:
            raise ValueError("Invalid file metadata")
        expected = _hex(metadata["sha256"], SHA)
        size = metadata["bytes"]
        if type(size) is not int or not 0 <= size <= MAX_FILE:
            raise ValueError("Invalid file size")
        total += size
        if total > MAX_TOTAL:
            raise ValueError("Release size limit exceeded")
        data = _read(_safe_file(root, name))
        if len(data) != size or _digest(data) != expected:
            raise ValueError("Release file checksum mismatch")
        if name.endswith(".py"):
            compile(data, name, "exec", dont_inherit=True)
    return manifest


def _receipt(value):
    if not isinstance(value, dict) or set(value) != {"revision", "manifest_sha256"}:
        raise ValueError("Invalid release receipt")
    _hex(value["revision"], REV)
    _hex(value["manifest_sha256"], SHA)
    return dict(value)


class RehearsalStore:
    """Isolated version store; active is a JSON pointer, not a live service."""
    def __init__(self, root, target):
        _required(target)
        self.root = Path(root)
        self.target = target
        if _link(self.root) or not self.root.is_dir():
            raise ValueError("Invalid rehearsal store")
        self.releases = self.root / "releases"
        if _link(self.releases) or not self.releases.is_dir():
            raise ValueError("Invalid release storage")
        self.state()

    @classmethod
    def create(cls, root, target):
        _required(target)
        root = Path(root)
        root.mkdir()  # fail if preexisting, including actual installation
        try:
            (root / "releases").mkdir()
            (root / "state.json").write_bytes(_json(
                {"schema": 1, "target": target, "active": None, "previous": None}))
            return cls(root, target)
        except BaseException:
            shutil.rmtree(root)
            raise

    def state(self):
        state = json.loads(_read(self.root / "state.json"))
        if (not isinstance(state, dict) or set(state) != {"schema", "target", "active", "previous"}
                or type(state["schema"]) is not int or state["schema"] != 1
                or state["target"] != self.target):
            raise ValueError("Invalid rehearsal state")
        for key in ("active", "previous"):
            if state[key] is not None:
                _receipt(state[key])
        if state["active"] is None and state["previous"] is not None:
            raise ValueError("Invalid previous pointer")
        return state

    @contextmanager
    def _lock(self):
        lock = self.root / ".update-lock"
        lock.mkdir()  # concurrent or interrupted rehearsal fails closed
        try:
            yield
        finally:
            lock.rmdir()

    def _check(self, receipt):
        receipt = _receipt(receipt)
        return verify_package(self.releases / receipt["revision"], self.target,
                              receipt["revision"], receipt["manifest_sha256"])

    def stage(self, package, receipt):
        receipt = _receipt(receipt)
        revision = receipt["revision"]
        with self._lock():
            self.state()
            manifest = verify_package(package, self.target, revision, receipt["manifest_sha256"])
            destination = self.releases / revision
            if destination.exists() or destination.is_symlink():
                self._check(receipt)  # idempotent only for exactly the same valid release
                return dict(receipt)
            temporary = Path(tempfile.mkdtemp(prefix=".stage-", dir=self.releases))
            try:
                # Copy only the verified allowlist, then re-verify the copy.
                for name in [*manifest["files"], MANIFEST]:
                    output = temporary / name
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(_read(_safe_file(Path(package), name)))
                verify_package(temporary, self.target, revision, receipt["manifest_sha256"])
                temporary.rename(destination)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        return dict(receipt)

    def _write(self, state):
        fd, name = tempfile.mkstemp(prefix=".state-", dir=self.root)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(_json(state))
                file.flush()
                os.fsync(file.fileno())
            os.replace(name, self.root / "state.json")
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def activate(self, receipt, *, expected_current):
        receipt = _receipt(receipt)
        with self._lock():
            state = self.state()
            if state["active"] != expected_current:
                raise ValueError("Active version conflict")
            self._check(receipt)
            if receipt != state["active"]:
                if state["active"] is not None:
                    self._check(state["active"])
                state["previous"], state["active"] = state["active"], receipt
                self._write(state)
            return state

    def rollback(self, *, expected_current):
        with self._lock():
            state = self.state()
            if state["active"] != expected_current or state["previous"] is None:
                raise ValueError("No matching rollback target")
            self._check(state["previous"])
            state["active"], state["previous"] = state["previous"], state["active"]
            self._write(state)
            return state


def rehearse_checkout(repo, revision):
    """CI smoke test for both actual source profiles; all outputs temporary."""
    results = {}
    with tempfile.TemporaryDirectory(prefix="jarvis-delivery-") as directory:
        root = Path(directory)
        for target in ("laptop", "server"):
            package = root / (target + "-package")
            receipt = build_package(repo, revision, target, package)
            store = RehearsalStore.create(root / target, target)
            store.stage(package, receipt)
            state = store.activate(receipt, expected_current=None)
            results[target] = {"active": state["active"], "files": len(store._check(receipt)["files"])}
    return {"scope": "offline_rehearsal", "live_deployment": False, "targets": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    print(json.dumps(rehearse_checkout(args.repo, args.revision), sort_keys=True))


if __name__ == "__main__":
    main()
