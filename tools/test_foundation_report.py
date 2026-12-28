import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from foundation_report import report
import json

class ReportTests(unittest.TestCase):
    def test_real_counters_and_forgetting_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"foundation_cursor.txt").write_text("488 1250 4 4\n")
            rows=["FOUNDATION_BEFORE loss=8 accuracy=0.1 tokens=100 perplexity=2980.96",
                  "FOUNDATION_AFTER loss=7 accuracy=0.2 tokens=100 perplexity=1096.63",
                  "DIALOGUE_BEFORE (1.0, 0.8, 54)", "DIALOGUE_AFTER (1.1, 0.7, 54)",
                  "FOUNDATION_COUNTS text_windows=36 text_targets=4560 replay_targets=40 completed_documents=4"]
            for phase in ("EXAM_BEFORE","EXAM"):
                for i in range(12):
                    ok = "true" if i==0 and phase=="EXAM_BEFORE" else "false"
                    rows.append(f'{phase} question="q{i}" generated="a" expected="b" exact={ok} status=Ok(Eos)')
            (root/"training.txt").write_text("\n".join(rows))
            with patch.dict(os.environ, GITHUB_RUN_ID="1",GITHUB_SHA="abc"):
                report(root,448,1)
            result=json.loads((root/"foundation.json").read_text())
            self.assertTrue(result["language_improved"])
            self.assertFalse(result["dialogue_retained"])
            self.assertEqual(len(result["lost_verified_answers"]),1)
