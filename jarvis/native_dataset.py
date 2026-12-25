"""Offline v0.3.2 adapter for pinned Dataset Factory exports.

IDs 4092..4095 are structural only. Input text is always byte BPE.
The demo curriculum has no authorization to enter the training export.
"""
import argparse
import json
import shutil
from pathlib import Path

from .dataset_factory import SPLITS, _hash, _json, _normal, verify_dataset
from .native_tokenizer import Tokenizer

USER, ASSISTANT, END, PAD = range(4092, 4096)
CONTEXT = 2048


def encode_pair(tokenizer, question, answer):
    prompt = tokenizer.encode(question)
    reply = tokenizer.encode(answer)
    if len(tokenizer.vocab) > USER or not prompt or not reply:
        raise ValueError("Invalid vocabulary or empty turn")
    ids = [USER, *prompt, ASSISTANT, *reply, END]
    if len(ids) > CONTEXT:
        raise ValueError("Context exceeded, refusing truncation")
    if tokenizer.decode(prompt) != question or tokenizer.decode(reply) != answer:
        raise ValueError("BPE round trip failed")
    return {"ids": ids, "answer_start": len(prompt) + 2}


def _load(root, pin):
    verify_dataset(root, pin)
    metadata = json.loads((root / "manifest.json").read_bytes())["files"]

    def records(name):
        data = (root / name).read_bytes()
        if _hash(data) != metadata[name]["sha256"]:
            raise ValueError("Dataset changed")
        return [json.loads(line) for line in data.splitlines()]

    provenance = records("provenance.jsonl")
    index = {(r["split"], r["line"]): r for r in provenance}
    if len(index) != len(provenance):
        raise ValueError("Duplicate provenance")
    seen = {}
    result = {}
    for split in SPLITS:
        rows = result[split] = []
        for i, record in enumerate(records(split + ".jsonl"), 1):
            ref = index.pop((split, i), None)
            if not ref or any(ref.get(k) is not True for k in ("privacy_reviewed", "rights_confirmed")):
                raise ValueError("Missing review")
            turns = record["messages"]
            if [m["role"] for m in turns] != ["user", "assistant"]:
                raise ValueError("Invalid roles")
            q, a = (m["content"] for m in turns)
            for kind, value in (("text", q), ("text", a), ("group", ref["group_id"]),
                                ("source", ref["source_ref"])):
                key = kind, _normal(value)
                if not key[1] or seen.setdefault(key, split) != split:
                    raise ValueError("Blank field or split leakage")
            rows.append((q, a))
        if not rows:
            raise ValueError("Empty split")
    if index:
        raise ValueError("Unused provenance")
    return result


def build(source, pin, destination, *, limit=1024):
    """Fit on train only. Keep the output private alongside the source export."""
    if type(limit) is not int or not 256 <= limit <= USER:
        raise ValueError("Invalid BPE limit")
    target = Path(destination)
    if Path(source).resolve() in target.resolve().parents:
        raise ValueError("Output inside source")
    rows = _load(Path(source), pin)
    train = [s for pair in rows["train"] for s in pair]
    if sum(len(s.encode()) for s in train) > 262144:
        raise ValueError("Pilot BPE training budget exceeded")
    tokenizer = Tokenizer.train(train, limit)
    files = {"bpe.json": tokenizer.dumps().encode()}
    tokenizer = Tokenizer.loads(files["bpe.json"])
    stats = {}
    for split, pairs in rows.items():
        encoded = [encode_pair(tokenizer, *pair) for pair in pairs]
        files[split + ".jsonl"] = b"".join(map(_json, encoded))
        stats[split] = {"examples": len(pairs), "max_context": max(len(r["ids"]) for r in encoded),
                        "tokens": sum(len(r["ids"]) for r in encoded),
                        "bytes": sum(len(s.encode()) for pair in pairs for s in pair)}
    manifest = {"version": "0.3.2", "dataset_sha256": pin, "model_vocab_size": 4096,
                "bpe_size": len(tokenizer.vocab), "fit_split": "train", "stats": stats,
                "special": dict(user=USER, assistant=ASSISTANT, end=END, pad=PAD),
                "files": {name: _hash(data) for name, data in files.items()},
                "weights_trained": False}
    files["manifest.json"] = _json(manifest)
    target.mkdir(mode=0o700)
    try:
        for name, data in files.items():
            (target / name).write_bytes(data)
            if (target / name).read_bytes() != data:
                raise IOError("Readback mismatch")
    except BaseException:
        shutil.rmtree(target)
        raise
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("pin")
    parser.add_argument("destination")
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
