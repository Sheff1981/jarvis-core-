import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from jarvis.science_admission import admit, GRANT_ID, PREVIEW_SHA
from jarvis.science_curriculum import preview
from jarvis.science_expansion import preview as expanded
from jarvis.science_review import canonical, sha
from jarvis.dialogue_corpus import DialogueCorpus

class ScienceAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        splits,_=preview()
        cls.raw=b''.join(canonical(dict(r,preview_split=s)) for s,rows in splits.items() for r in rows)
        cls.rows=[json.loads(line) for line in cls.raw.splitlines()]

    def test_exact_published_preview(self):
        self.assertEqual(sha(self.raw),PREVIEW_SHA)

    def test_admit_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'new'
            report=admit(self.raw,path,owner_grant=GRANT_ID,acquired_at='2026-12-25')
            self.assertEqual(report['granted_records'],320)
            self.assertEqual(report['external_holdout_records'],80)
            self.assertEqual([report['native_stats'][s]['examples'] for s in ('train','validation','test')],[240,40,40])
            self.assertFalse(report['weights_trained'])
            db=DialogueCorpus(path/'corpus.sqlite3')
            self.assertEqual(len(db.training_rows()),320)
            self.assertFalse({'language','physics'} & {r['group_id'] for r in db.training_rows()})
            hold=[json.loads(l) for l in (path/'external-holdout.jsonl').read_bytes().splitlines()]
            self.assertTrue(all(r['training_eligible'] is False for r in hold))
            with self.assertRaises(FileExistsError): admit(self.raw,path,owner_grant=GRANT_ID,acquired_at='2026-12-25')
            self.assertTrue((path/'admission.json').exists())

    def test_grant_and_date_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'new'
            for grant,date in (('', '2026-12-25'),(GRANT_ID,'2026-12-24')):
                with self.assertRaises(PermissionError): admit(self.raw,path,owner_grant=grant,acquired_at=date)
            self.assertFalse(path.exists())

    def test_tamper_no_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'new'
            with self.assertRaises(ValueError): admit(self.raw+b'\n',path,owner_grant=GRANT_ID,acquired_at='2026-12-25')
            self.assertFalse(path.exists())

    def test_failure_removes_only_new_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); sentinel=root/'keep'; sentinel.write_text('safe')
            with patch('jarvis.science_admission.export_dataset',side_effect=RuntimeError('test')):
                with self.assertRaises(RuntimeError): admit(self.raw,root/'new',owner_grant=GRANT_ID,acquired_at='2026-12-25')
            self.assertFalse((root/'new').exists()); self.assertEqual(sentinel.read_text(),'safe')

    def test_expansion(self):
        r=expanded(self.rows)
        self.assertEqual(len(r),40); self.assertEqual(len({x['group_id'] for x in r}),20)
        self.assertEqual(len({x['digest'] for x in r}),40)
        self.assertTrue(all(x['training_eligible'] is False and x['review_status']=='pending' for x in r))
        self.assertEqual(r,expanded(self.rows))
        with self.assertRaises(ValueError): expanded(self.rows+r)
