"""Extract deterministic weighted fragments from the training split only."""
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

root, out = map(Path, sys.argv[1:])
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
src = root / "train.jsonl"
with src.open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != manifest["outputs"]["train.jsonl"]["sha256"]:
        raise ValueError("Training split hash mismatch")
counts = collections.Counter()
rows = 0
pattern = re.compile(r"\s+|\w+|[^\w\s]+")
with src.open(encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        rows += 1
        for message in row["messages"]:
            counts.update(part for part in pattern.findall(message["content"]) if len(part.encode("utf-8")) <= 256)
if rows != manifest["counts"]["train"]:
    raise ValueError("Training split count mismatch")
ranked = sorted(((s, n) for s, n in counts.items() if n >= 3), key=lambda x: (-x[1], x[0]))[:300000]
with out.open("x", encoding="ascii") as f:
    for text, n in ranked:
        f.write(f"{n}\t{text.encode('utf-8').hex()}\n")
print("VOCAB_FRAGMENTS", json.dumps({"rows":rows,"distinct":len(counts),"retained":len(ranked),"retained_bytes":sum(len(s.encode("utf-8")) for s,_ in ranked),"source_training_approved":manifest["training_approved"],"minimum_frequency":3}))
