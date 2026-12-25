"""N3 adapter prototype; registry must be trusted and externally verified."""
import hashlib
import json
import unittest
from science_corpus_gate import canonical, digest, build_manifest

def adapt(raw, source_sha, registry, family_map, holdout_families, holdout_texts):
    if hashlib.sha256(raw).hexdigest() != source_sha:
        raise ValueError("Source pin mismatch")
    rows = []
    grants = {}
    lineage = {}
    for line in raw.splitlines():
        r = json.loads(line)
        old = r["digest"]
        if old != digest([r["user_text"], r["assistant_text"]]):
            raise ValueError("Unsupported or invalid legacy digest")
        if old in lineage:
            raise ValueError("Duplicate legacy record")
        entry = registry.get(old)
        if not entry or entry.get("active") is not True or entry.get("source_sha256") != source_sha:
            raise ValueError("Missing original grant")
        if entry.get("partition") != "train" or entry.get("review_status") != "approved":
            raise ValueError("Not approved train data")
        family = family_map[r["group_id"]]
        if entry.get("family") != family or entry.get("language") != r["language"]:
            raise ValueError("Registry metadata mismatch")
        grant_id = entry["grant_id"]
        grant = grants.setdefault(grant_id, dict(active=True, source_sha256=source_sha, digests=[]))
        grant["digests"].append(old)
        rows.append(dict(user_text=r["user_text"], assistant_text=r["assistant_text"], digest=old, family=family, language=r["language"], source_sha256=source_sha, grant_id=grant_id, review_status="approved"))
        lineage[old] = dict(original_digest=old, original_group=r["group_id"])
    manifest = build_manifest(rows, grants, holdout_families, holdout_texts)
    return [dict(r, **lineage[r["digest"]]) for r in manifest]

class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(user_text="2+2?", assistant_text="4", group_id="v1:math", language="en")
        self.d = self.row["digest"] = digest(["2+2?", "4"])
        self.raw = canonical(self.row)
        self.pin = hashlib.sha256(self.raw).hexdigest()
        self.registry = {self.d:dict(active=True,source_sha256=self.pin,partition="train",review_status="approved",family="math",language="en",grant_id="g")}
    def run_adapter(self, holdout=()):
        return adapt(self.raw,self.pin,self.registry,{"v1:math":"math"},holdout,())
    def test_lineage(self):
        self.assertEqual(self.run_adapter()[0]["original_digest"],self.d)
    def test_pin(self):
        self.raw += b" "
        with self.assertRaises(ValueError): self.run_adapter()
    def test_holdout(self):
        with self.assertRaises(ValueError): self.run_adapter(("math",))
    def test_partition(self):
        self.registry[self.d]["partition"]="test"
        with self.assertRaises(ValueError): self.run_adapter()
    def test_revocation(self):
        self.registry[self.d]["active"]=False
        with self.assertRaises(ValueError): self.run_adapter()
    def test_metadata(self):
        self.registry[self.d]["family"]="other"
        with self.assertRaises(ValueError): self.run_adapter()

if __name__ == "__main__":
    unittest.main()
