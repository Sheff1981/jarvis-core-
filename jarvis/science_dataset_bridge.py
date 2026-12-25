"""Read-only bridge for existing Dataset Factory exports; no new grants."""
import json
from pathlib import Path
from .dataset_factory import verify_dataset, SPLITS, _normal
from .dialogue_corpus import dialogue_digest

def inspect_export(directory, expected_sha256):
    root = Path(directory)
    verify_dataset(root, expected_sha256)
    provenance = {}
    for line in (root / "provenance.jsonl").read_bytes().splitlines():
        p = json.loads(line)
        key = (p["split"], p["line"])
        if key in provenance or p["split"] not in SPLITS:
            raise ValueError("Invalid provenance index")
        provenance[key] = p
    owners = {}
    counts = {}
    for split in SPLITS:
        counts[split] = 0
        for i, line in enumerate((root / (split + ".jsonl")).read_bytes().splitlines(), 1):
            p = provenance.pop((split, i))
            messages = json.loads(line)["messages"]
            if [m["role"] for m in messages] != ["user", "assistant"]:
                raise ValueError("Invalid dialogue")
            q, a = (m["content"] for m in messages)
            if dialogue_digest(q, a) != p["digest"]:
                raise ValueError("Dialogue digest mismatch")
            if p["rights_confirmed"] is not True or p["privacy_reviewed"] is not True:
                raise ValueError("Review missing")
            for key in (("group", p["group_id"].casefold()), ("source", p["source_ref"].casefold()), ("text", _normal(q)), ("text", _normal(a))):
                if owners.setdefault(key, split) != split:
                    raise ValueError("Cross-partition overlap")
            counts[split] += 1
    if provenance:
        raise ValueError("Unmatched provenance")
    verify_dataset(root, expected_sha256)
    return {"dataset_sha256": expected_sha256, "counts": counts, "weights_trained": False, "new_grants": False}
