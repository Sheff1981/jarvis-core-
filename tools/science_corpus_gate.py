"""Standalone N3 corpus admission gate. No implicit grants or training."""
import hashlib
import json
import unicodedata
import unittest

def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode("utf-8")

def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()

def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())

def build_manifest(rows, grants, holdout_families, holdout_texts):
    """Inputs must originate from a trusted review registry; this is not authentication."""
    result = []
    seen = set()
    prompts = set()
    reserved = {normalize(t) for t in holdout_texts}
    for row in rows:
        for field in ("user_text","assistant_text","family","language","source_sha256","digest","grant_id","review_status"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError("Missing or invalid "+field)
        if row["language"] not in ("ru","en"):
            raise ValueError("Unsupported language")
        if row["review_status"] != "approved":
            raise ValueError("Review required")
        d = digest([row["user_text"],row["assistant_text"]])
        if d != row["digest"] or d in seen:
            raise ValueError("Invalid or duplicate digest")
        grant = grants.get(row["grant_id"], {})
        if grant.get("active") is not True or grant.get("source_sha256") != row["source_sha256"] or d not in grant.get("digests", ()):
            raise ValueError("Missing scoped grant")
        if row["family"] in holdout_families:
            raise ValueError("Holdout family overlap")
        q = normalize(row["user_text"])
        if q in prompts or q in reserved or normalize(row["assistant_text"]) in reserved:
            raise ValueError("Text overlap")
        seen.add(d)
        prompts.add(q)
        result.append({k:row[k] for k in ("digest","source_sha256","family","language","grant_id","review_status")} | {"partition":"train"})
    return sorted(result,key=lambda r:r["digest"])

class GateTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(user_text="2+2?",assistant_text="4",family="arithmetic",language="en",source_sha256="a"*64,grant_id="g",review_status="approved")
        self.row["digest"]=digest(["2+2?","4"])
        self.grants={"g":dict(active=True,source_sha256="a"*64,digests=[self.row["digest"]])}
    def run_gate(self, rows=None, families=(), texts=()):
        return build_manifest([self.row] if rows is None else rows,self.grants,families,texts)
    def test_valid(self):
        self.assertEqual(self.run_gate()[0]["partition"],"train")
    def test_missing_grant(self):
        self.grants.clear()
        with self.assertRaises(ValueError): self.run_gate()
    def test_revoked(self):
        self.grants["g"]["active"]=False
        with self.assertRaises(ValueError): self.run_gate()
    def test_tampered(self):
        self.row["assistant_text"]="5"
        with self.assertRaises(ValueError): self.run_gate()
    def test_family(self):
        with self.assertRaises(ValueError): self.run_gate(families={"arithmetic"})
    def test_text(self):
        with self.assertRaises(ValueError): self.run_gate(texts=["２+２?"])
    def test_duplicate(self):
        with self.assertRaises(ValueError): self.run_gate([self.row,self.row])
    def test_pending(self):
        self.row["review_status"]="pending"
        with self.assertRaises(ValueError): self.run_gate()
    def test_deterministic(self):
        self.assertEqual(canonical(self.run_gate()),canonical(self.run_gate()))

if __name__=="__main__":
    unittest.main()
