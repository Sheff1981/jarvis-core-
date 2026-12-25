"""Data preparation only; does not train or execute a model."""
import json
import hashlib
from collections import Counter
from .mathematical_dataset import generate
from .mathematical_academy import generate_advanced

def prepare(count=1000, seed=20261225):
    splits = {s: [] for s in ("train", "validation", "test")}
    seen = set()
    for row in generate(count, seed) + generate_advanced(count, seed):
        key = row["id"]
        if key in seen:
            raise ValueError("Duplicate exercise")
        seen.add(key)
        prompts = {"en": row.get("prompt_en", row.get("prompt"))}
        if "prompt_ru" in row:
            prompts["ru"] = row["prompt_ru"]
        for language, prompt in prompts.items():
            if not isinstance(prompt,str) or not prompt or not row["answer"]:
                raise ValueError("Empty exercise")
            splits[row["split"]].append({"group":key,"language":language,
                "topic":row["topic"],"prompt":prompt,"answer":row["answer"]})
    return splits

def export(count=1000, seed=20261225):
    result = {}
    manifest = {}
    for split, rows in prepare(count,seed).items():
        payload = "".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in rows).encode("utf-8")
        result[split] = payload
        manifest[split] = {"sha256":hashlib.sha256(payload).hexdigest(),
            "records":len(rows),"topics":dict(Counter(r["topic"] for r in rows))}
    return result, manifest
