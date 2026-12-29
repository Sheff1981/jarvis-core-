import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from prepare_1b_gpu_probe import extract_file, check_corpus

class ProbeInputs(unittest.TestCase):
    def test_exact_member_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zpath = root / "data.zip"
            with zipfile.ZipFile(zpath, "w") as z:
                z.writestr("../outside", "ignored")
                z.writestr("nested/vocab.jrvbpe", b"vocab")
            extract_file(zpath, "vocab.jrvbpe", root / "vocab.jrvbpe")
            self.assertEqual((root / "vocab.jrvbpe").read_bytes(), b"vocab")
            self.assertFalse((root.parent / "outside").exists())
            with zipfile.ZipFile(zpath, "a") as z:
                z.writestr("another/vocab.jrvbpe", b"duplicate")
            with self.assertRaises(ValueError):
                extract_file(zpath, "vocab.jrvbpe", root / "rejected")

    def test_verify_split_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"JRVTEXT1" + (0).to_bytes(4, "little")
            for split in ("train", "validation"):
                (root / (split + ".jrvtext")).write_bytes(data)
            manifest = {"splits": {s: {"sha256": hashlib.sha256(data).hexdigest()} for s in ("train", "validation")}}
            (root / "manifest.json").write_text(json.dumps(manifest))
            check_corpus(root)
            (root / "validation.jrvtext").write_bytes(data + b"x")
            with self.assertRaises(ValueError):
                check_corpus(root)

if __name__ == "__main__":
    unittest.main()
