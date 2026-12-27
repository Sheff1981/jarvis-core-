"""Audit staged texts without granting training permission."""
import hashlib
import json
import pathlib
import sys
import re
def audit(root):
    seen=set()
    ids=set()
    files=set()
    total=0
    words=0
    duplicates=0
    short=0
    for line in (root/"manifest.jsonl").read_text(encoding="utf-8").splitlines():
        r=json.loads(line)
        name=r["file"]
        if not re.fullmatch(r"[0-9]+\.txt",name) or name in files:
            raise ValueError("Invalid or repeated filename")
        files.add(name)
        p=root/name
        if p.is_symlink() or not p.is_file() or p.stat().st_size>65536:
            raise ValueError("Invalid staged file")
        data=p.read_bytes()
        if len(data)!=r["bytes"] or hashlib.sha256(data).hexdigest()!=r["sha256"]:
            raise ValueError("Integrity failure: "+name)
        if r["pageid"] in ids or r["training_approved"] is not False:
            raise ValueError("Invalid provenance or admission")
        ids.add(r["pageid"])
        text=data.decode("utf-8")
        normalized=" ".join(text.casefold().split())
        if normalized in seen:
            duplicates+=1
            continue
        seen.add(normalized)
        n=len(text.split())
        if n<100:
            short+=1
            continue
        total+=len(data)
        words+=n
    if files!={p.name for p in root.glob("*.txt")}:
        raise ValueError("Untracked staged files")
    return dict(staged=len(files),unique=len(seen),duplicates=duplicates,short=short,quality_candidates=len(seen)-short,candidate_bytes=total,candidate_words=words,training_approved=False)
if __name__=="__main__":
    print(json.dumps(audit(pathlib.Path(sys.argv[1])),ensure_ascii=False))
