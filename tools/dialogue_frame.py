"""Stream a normalized dialogue split into the dependency-free Rust wire format."""
import argparse
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

MAGIC = b"JRVDLG01"
ROLES = {"system": 0, "user": 1, "assistant": 2}
MAX_BYTES = 1 << 20

def convert(root, split, output):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    src = root / (split + ".jsonl")
    expected = manifest["outputs"][src.name]
    with src.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected["sha256"], "Input hash mismatch"
    approved = manifest.get("training_approved") is True
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    temp = None
    count = 0
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as dst, src.open("rb") as f:
            temp = Path(dst.name)
            dst.write(MAGIC + bytes([approved]))
            for raw in f:
                row = json.loads(raw)
                if approved and row.get("training_approved") is not True:
                    raise ValueError("Record approval mismatch")
                messages = row["messages"]
                if not messages or len(messages) > 65536:
                    raise ValueError("Invalid message count")
                encoded = [(ROLES[m["role"]], m["content"].encode("utf-8")) for m in messages]
                core = encoded[1:] if encoded[0][0] == 0 else encoded
                if not core or len(core) % 2 or any(role != (1 if i % 2 == 0 else 2) or not text.strip() for i, (role, text) in enumerate(core)):
                    raise ValueError("Invalid dialogue roles")
                if sum(len(text) for _, text in encoded) > MAX_BYTES:
                    raise ValueError("Dialogue exceeds frame budget")
                dst.write(struct.pack("<I", len(encoded)))
                for role, text in encoded:
                    dst.write(struct.pack("<BI", role, len(text)))
                    dst.write(text)
                count += 1
            if count != manifest["counts"][split]:
                raise ValueError("Record count mismatch")
            dst.write(struct.pack("<I", 0))
            dst.flush()
            os.fsync(dst.fileno())
        os.link(temp, output)
        print(f"FRAME_COUNT={count} TRAINING_APPROVED={approved}")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=["train", "validation", "test"])
    p.add_argument("output", type=Path)
    a = p.parse_args()
    convert(a.root, a.split, a.output)
