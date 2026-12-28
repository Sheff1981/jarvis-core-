import hashlib
import csv
import json
import pathlib
import sys

def audit(root):
    seen=set()
    pages=set()
    report=[]
    for path in sorted(root.glob("*.txt")):
        meta=root/("metadata.json" if path.name=="text.txt" else path.stem+".json")
        row=json.loads(meta.read_text(encoding="utf-8"))
        raw=path.read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        if digest!=row["sha256"] or len(raw)!=row["bytes"] or not 0<len(raw)<=65536:
            raise ValueError(f"Integrity failure: {path}")
        normalized=" ".join(raw.decode("utf-8").casefold().split())
        if not any(c.isalpha() for c in normalized):
            raise ValueError(f"No alphabetic content: {path}")
        if normalized in seen or row["pageid"] in pages:
            raise ValueError(f"Duplicate document: {path}")
        seen.add(normalized)
        pages.add(row["pageid"])
        report.append({"title":row["title"],"bytes":len(raw),"sha256":digest,"revision":row["revision"],"review_status":"PENDING"})
    if not report:
        raise ValueError("Empty corpus")
    return {"documents":len(report),"bytes":sum(r["bytes"] for r in report),"records":report,"training_approved":False}

def approved_records(report, registry):
    with registry.open(encoding="utf-8", newline="") as f:
        rows=list(csv.DictReader(f, delimiter="\t"))
    keys={}
    for row in rows:
        key=(row["title"],int(row["revision"]),row["sha256"])
        if key in keys:
            raise ValueError("Duplicate review identity")
        keys[key]=row
    approved=[]
    for record in report["records"]:
        key=(record["title"],record["revision"],record["sha256"])
        row=keys.get(key)
        if row and row["review_status"]=="APPROVED" and row["license"] not in ("","UNVERIFIED"):
            approved.append(record)
    return approved

if __name__=="__main__":
    report=audit(pathlib.Path(sys.argv[1]))
    if len(sys.argv)==3:
        report["approved_records"]=approved_records(report,pathlib.Path(sys.argv[2]))
        report["training_approved"]=len(report["approved_records"])==report["documents"]
    print(json.dumps(report,ensure_ascii=False,indent=2))
