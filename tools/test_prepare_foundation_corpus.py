import gzip
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from prepare_foundation_corpus import write_corpus, MAGIC

class FoundationDataTests(unittest.TestCase):
    def test_splits_dedup_and_frame_integrity(self):
        rows = [{"id": i, "url": f"https://ru.wikipedia.org/?curid={i}", "title": str(i),
                 "text": f"Русский связный текст. Номер статьи {i}. " * 4} for i in range(600)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"data"
            write_corpus(rows+[rows[0]], root)
            m = json.loads((root/"manifest.json").read_text())
            self.assertEqual(m["duplicates"], 1)
            seen = set()
            count = 0
            for split, info in m["splits"].items():
                data = (root/(split+".jrvtext")).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), info["sha256"])
                self.assertTrue(data.startswith(MAGIC))
                cursor = len(MAGIC)
                n = 0
                while True:
                    length, = struct.unpack_from("<I", data, cursor)
                    cursor += 4
                    if not length: break
                    digest = hashlib.sha256(data[cursor:cursor+length]).digest()
                    self.assertNotIn(digest, seen)
                    seen.add(digest)
                    cursor += length
                    n += 1
                self.assertEqual(cursor, len(data))
                self.assertEqual(n, info["documents"])
                count += n
            self.assertEqual(count, 600)
            with gzip.open(root/"articles.jsonl.gz", "rt") as f:
                self.assertEqual(sum(1 for _ in f), 600)

if __name__ == "__main__":
    unittest.main()
