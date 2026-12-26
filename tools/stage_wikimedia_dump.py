"""Stage Russian Wikimedia XML dump revisions; never auto-admit training data."""
import argparse
import bz2
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

def stage(source, output, limit):
    output.mkdir(parents=True, exist_ok=False)
    total = count = 0
    opener = bz2.open if source.suffix == ".bz2" else open
    with opener(source, "rb") as stream, (output / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
        events = ET.iterparse(stream, events=("start", "end"))
        _, root = next(events)
        for event, page in events:
            if event != "end" or page.tag.rsplit("}", 1)[-1] != "page":
                continue
            def field(node, name):
                return node.findtext("{*}" + name)
            revision = page.find("{*}revision")
            if field(page, "ns") == "0" and revision is not None and page.find("{*}redirect") is None:
                title = field(page, "title")
                page_id = field(page, "id")
                rev_id = field(revision, "id")
                raw = (field(revision, "text") or "").encode("utf-8")
                if title and page_id and page_id.isdecimal() and rev_id and rev_id.isdecimal() and 0 < len(raw) <= 1024*1024:
                    if total + len(raw) > limit:
                        break
                    digest = hashlib.sha256(raw).hexdigest()
                    name = f"{page_id}-{rev_id}.wiki"
                    (output / name).write_bytes(raw)
                    manifest.write(json.dumps(dict(title=title, page_id=page_id, revision=rev_id, file=name, sha256=digest, bytes=len(raw), format="wikitext", review_status="PENDING"), ensure_ascii=False) + "\n")
                    total += len(raw)
                    count += 1
            root.clear()
    print(json.dumps(dict(documents=count, raw_bytes=total, training_approved=False)))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--max-mib", type=int, default=128)
    a = p.parse_args()
    if not 1 <= a.max_mib <= 1024:
        p.error("max-mib must be 1..1024")
    stage(a.source, a.output, a.max_mib*1024*1024)
