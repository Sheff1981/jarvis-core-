import json
import os
import unittest
from pathlib import Path

from jarvis.science_review import audit, canonical, sha


class ScienceReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = os.environ.get('JARVIS_SCIENCE_REVIEW_FIXTURE')
        if fixture:
            cls.raw = Path(fixture).read_bytes()
        else:
            from jarvis.science_curriculum import preview
            splits, _ = preview()
            cls.raw = b''.join(canonical(dict(row, preview_split=split))
                               for split, rows in splits.items() for row in rows)

    def modify(self, transform):
        rows = [json.loads(line) for line in self.raw.splitlines()]
        transform(rows)
        raw = b''.join(map(canonical, rows))
        with self.assertRaises(ValueError):
            audit(raw, sha(raw))

    def test_complete(self):
        report = audit(self.raw, sha(self.raw))
        self.assertEqual(report['records_verified'], 400)
        self.assertEqual(report['languages'], {'ru':200,'en':200})
        self.assertFalse(report['training_eligible'])
        self.assertFalse(report['weights_trained'])

    def test_wrong_pin(self):
        with self.assertRaises(ValueError): audit(self.raw, '0'*64)

    def test_wrong_answer_even_if_rehashed(self):
        def change(rows):
            rows[0]['assistant_text'] = 'wrong'
            rows[0]['digest'] = sha(canonical([rows[0]['user_text'], 'wrong']))
        self.modify(change)

    def test_admission_rejected(self):
        self.modify(lambda rows: rows[0].update(training_eligible=True))

    def test_family_leakage(self):
        self.modify(lambda rows: rows[0].update(preview_split='test' if rows[0]['preview_split']!='test' else 'train'))

    def test_missing_and_duplicate(self):
        self.modify(lambda rows: rows.pop())
        self.modify(lambda rows: rows.append(rows[0]))

    def test_provenance_tamper(self):
        self.modify(lambda rows: rows[0].update(source_ref='unknown'))

    def test_unrecognized_text(self):
        self.modify(lambda rows: rows[0].update(user_text='Unknown'))
