"""Deterministic, explicitly rights-reviewed dialogue dataset; no training or upload."""
import hashlib
import json
import shutil
import unicodedata
from pathlib import Path

from jarvis.dialogue_benchmark import CASES
from jarvis.dialogue_corpus import DialogueCorpus

SPLITS = ("train", "validation", "test")


def _normal(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _partition(rows):
    # Disallow overlap with current public benchmark, which is not a hidden holdout.
    benchmark = {_normal(turn) for case in CASES for turn in case["turns"]}
    prompts = {}
    seen = set()
    owners = {}
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    keep = []
    for i, row in enumerate(rows):
        user, reply = _normal(row["user_text"]), _normal(row["assistant_text"])
        if user in benchmark or reply in benchmark:
            raise ValueError("Public benchmark overlap")
        if user in prompts and prompts[user] != reply:
            raise ValueError("Conflicting responses for normalized prompt")
        prompts[user] = reply
        # Connect rows sharing document/session, prompt or answer, including duplicates.
        keys = (("source", row["source_ref"].casefold()), ("group", row["group_id"].casefold()),
                ("text", user), ("text", reply))
        for key in keys:
            if key in owners:
                parent[find(i)] = find(owners[key])
            else:
                owners[key] = i
        if (user, reply) not in seen:
            keep.append(i)
            seen.add((user, reply))

    by_root = {}
    for i in keep:
        by_root.setdefault(find(i), []).append(rows[i])
    groups = list(by_root.values())
    if len(groups) < 3:
        raise ValueError("At least three independent groups required for train/validation/test")
    groups.sort(key=lambda group: _hash(_json(sorted(row["digest"] for row in group))))
    count = max(1, len(groups) // 10)
    result = {key: [] for key in SPLITS}
    for i, group in enumerate(groups):
        split = "test" if i < count else "validation" if i < 2 * count else "train"
        result[split].extend(group)
    for group in result.values():
        group.sort(key=lambda row: row["digest"])
    return result, len(rows) - len(keep)


def export_dataset(db_path, output_dir, *, min_examples=10):
    """Export a new immutable-by-convention directory with manifest written last.

    Revocations affect future exports; previously copied versions require explicit
    offline inventory and deletion by the operator.
    """
    if type(min_examples) is not int or not 3 <= min_examples <= 10000:
        raise ValueError("Invalid minimum")
    # Existing path only; never accidentally create an empty data source.
    if not Path(db_path).is_file():
        raise FileNotFoundError("Corpus database is missing")
    rows = DialogueCorpus(db_path).training_rows()
    if len(rows) < min_examples:
        raise ValueError("Insufficient rights-reviewed examples")
    splits, deduplicated = _partition(rows)
    if sum(map(len, splits.values())) < min_examples:
        raise ValueError("Insufficient examples after deduplication")
    target = Path(output_dir)
    target.mkdir()  # exclusive, existing parent only; no overwrite
    try:
        files = {}
        provenance = []
        for split, examples in splits.items():
            name = split + ".jsonl"
            lines = []
            for row in examples:
                lines.append(_json({"messages": [
                    {"role": "user", "content": row["user_text"]},
                    {"role": "assistant", "content": row["assistant_text"]}]}))
                provenance.append({"split": split, "line": len(lines),
                                   **{k: row[k] for k in ("digest", "source", "license_id",
                                      "source_ref", "group_id", "acquired_at", "created_at",
                                      "reviewed_by", "training_reviewed_at")},
                                   "rights_confirmed": True, "privacy_reviewed": True})
            data = b"".join(lines)
            (target / name).write_bytes(data)
            files[name] = {"sha256": _hash(data), "bytes": len(data), "examples": len(lines)}
        data = b"".join(_json(item) for item in provenance)
        (target / "provenance.jsonl").write_bytes(data)
        files["provenance.jsonl"] = {"sha256": _hash(data), "bytes": len(data), "examples": len(provenance)}
        manifest = {"schema": 1, "algorithm": "normalized-connected-groups-v1",
                    "examples": len(provenance), "deduplicated": deduplicated,
                    "files": files, "trained": False, "hidden_benchmark_accepted": False}
        manifest["dataset_sha256"] = _hash(_json(manifest))
        (target / "manifest.json").write_bytes(_json(manifest))
        verify_dataset(target, manifest["dataset_sha256"])
        return manifest
    except BaseException:
        shutil.rmtree(target)
        raise


def verify_dataset(directory, expected_sha256):
    """Check a pinned manifest and exact file bytes; not an authenticity signature."""
    root = Path(directory)
    expected_names = {split + ".jsonl" for split in SPLITS} | {"provenance.jsonl"}
    if (root.is_symlink() or not root.is_dir()
            or {p.name for p in root.iterdir()} != expected_names | {"manifest.json"}):
        raise ValueError("Unexpected dataset contents")

    def read(name, maximum):
        p = root / name
        info = p.lstat()
        if (p.is_symlink() or getattr(info, "st_file_attributes", 0) & 0x400
                or not p.is_file() or info.st_size > maximum):
            raise ValueError("Invalid dataset file")
        return p.read_bytes()

    manifest = json.loads(read("manifest.json", 65536))
    if not isinstance(manifest, dict):
        raise ValueError("Invalid manifest")
    digest = manifest.pop("dataset_sha256", None)
    if (digest != expected_sha256 or _hash(_json(manifest)) != digest
            or manifest.get("schema") != 1
            or set(manifest.get("files", {})) != expected_names):
        raise ValueError("Dataset manifest mismatch")
    for name, metadata in manifest["files"].items():
        data = read(name, 100 * 1024 * 1024)
        if (len(data) != metadata["bytes"] or _hash(data) != metadata["sha256"]
                or len(data.splitlines()) != metadata["examples"]):
            raise ValueError("Dataset file mismatch")
    return True
