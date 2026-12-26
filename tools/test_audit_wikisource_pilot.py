import pathlib
import tempfile
import unittest
from audit_wikisource_pilot import approved_records

class ReviewTests(unittest.TestCase):
    def test_exact_identity(self):
        record={"title":"Example","revision":1,"sha256":"a"*64}
        report={"records":[record]}
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/"review.tsv"
            header="title\trevision\tsha256\tauthor\tlicense\treview_status\n"
            for revision,digest,license,status,expected in [
                (1,"a"*64,"CC0","APPROVED",1),
                (2,"a"*64,"CC0","APPROVED",0),
                (1,"b"*64,"CC0","APPROVED",0),
                (1,"a"*64,"UNVERIFIED","APPROVED",0),
                (1,"a"*64,"CC0","PENDING",0),
            ]:
                p.write_text(header+f"Example\t{revision}\t{digest}\tAuthor\t{license}\t{status}\n",encoding="utf-8")
                self.assertEqual(len(approved_records(report,p)),expected)

if __name__=="__main__":
    unittest.main()
