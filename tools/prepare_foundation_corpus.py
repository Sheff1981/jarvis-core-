"""Lossless article-level text splits from an immutable Russian Wikipedia shard."""
import argparse
import gzip
import hashlib
import json
import sqlite3
import struct
import unicodedata
from pathlib import Path

REVISION = "90f4255398cf28a623e5843079bd99bce484e8ba"
SHARDS = ("train-00000-of-00021.parquet",)
MAGIC = b"JRVTEXT1"
MAX_BYTES = 1 << 20

def write_corpus(rows, root):
    root.mkdir(exist_ok=False, parents=True)
    db = sqlite3.connect(root / "stage.sqlite")
    db.execute("CREATE TABLE docs (digest BLOB PRIMARY KEY, split TEXT, id TEXT, title TEXT, url TEXT, text BLOB)")
    skipped = duplicates = 0
    for row in rows:
        text = unicodedata.normalize("NFC", row["text"]).strip()
        raw = text.encode("utf-8")
        if len(raw) < 80 or len(raw) > MAX_BYTES or not any("а" <= c.lower() <= "я" for c in text):
            skipped += 1
            continue
        key = hashlib.sha256(raw).digest()
        bucket = int.from_bytes(key[:8], "big") % 100
        split = "validation" if bucket == 0 else "test" if bucket == 1 else "train"
        duplicates += db.execute("INSERT OR IGNORE INTO docs VALUES (?,?,?,?,?,?)",
                                 (key, split, str(row["id"]), row["title"], row["url"], raw)).rowcount == 0
    db.commit()
    manifest = {"schema": 1, "source": "wikimedia/wikipedia", "config": "20231101.ru",
                "revision": REVISION, "shards": list(SHARDS), "skipped": skipped,
                "duplicates": duplicates, "splits": {}}
    with (root / "articles.jsonl.gz").open("wb") as raw_index, gzip.GzipFile(fileobj=raw_index, mode="wb", mtime=0) as idx:
        for split in ("train", "validation", "test"):
            path = root / (split + ".jrvtext")
            count = total = 0
            with path.open("xb") as out:
                out.write(MAGIC)
                for key, id_, title, url, raw in db.execute("SELECT digest,id,title,url,text FROM docs WHERE split=? ORDER BY digest", (split,)):
                    idx.write((json.dumps({"split": split, "sha256": key.hex(), "id": id_, "title": title, "url": url}, ensure_ascii=False)+"\n").encode())
                    out.write(struct.pack("<I", len(raw)))
                    out.write(raw)
                    count += 1
                    total += len(raw)
                out.write(struct.pack("<I", 0))
            with path.open("rb") as f:
                manifest["splits"][split] = {"documents": count, "bytes": total, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}
            if not count:
                raise ValueError(f"Empty {split} split")
    db.close()
    (root / "stage.sqlite").unlink()
    with (root / "articles.jsonl.gz").open("rb") as f:
        manifest["index_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(manifest, ensure_ascii=False), flush=True)

def parquet_rows(paths):
    import pyarrow.parquet as pq
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["id","title","url","text"]):
            yield from batch.to_pylist()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("parquet", type=Path, nargs="+")
    a = p.parse_args()
    if tuple(x.name for x in a.parquet) != SHARDS:
        p.error("Unexpected shard list")
    write_corpus(parquet_rows(a.parquet), a.output)
