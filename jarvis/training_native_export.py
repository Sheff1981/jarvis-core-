"""Portable reference weights; inference parity is not yet established."""
import hashlib
import json
import struct
import unittest
from .training_rotary_language import RotaryLanguageModel, TRAIN

def export(model):
    weights=struct.pack("<"+"f"*len(model.params),*(p.data for p in model.params))
    metadata={"schema":1,"architecture":"rotary-reference","dtype":"f32-le","vocab":model.vocab,"context":model.context,"width":len(model.tokens[0]),"layers":len(model.blocks),"heads":model.blocks[0].heads,"parameter_count":len(model.params),"layout":"python-reference-params-v1","sha256":hashlib.sha256(weights).hexdigest()}
    return metadata,weights

def reproduce():
    model=RotaryLanguageModel(vocab=4,d=4,context=8,layers=2,seed=101)
    for i in range(240):
        model.train_step(TRAIN[i%len(TRAIN)])
    return export(model)

class ExportTests(unittest.TestCase):
    def test_format(self):
        m=RotaryLanguageModel(vocab=4,d=4,layers=2)
        meta,raw=export(m)
        self.assertEqual(len(raw),4*len(m.params))
        self.assertEqual(meta["sha256"],hashlib.sha256(raw).hexdigest())
        self.assertEqual(meta["parameter_count"],532)
    def test_training_changes_export(self):
        m=RotaryLanguageModel(vocab=4,d=4,layers=2)
        before=export(m)[1]
        m.train_step(TRAIN[0])
        self.assertNotEqual(before,export(m)[1])

if __name__=="__main__":
    import pathlib
    import sys
    if len(sys.argv)!=2:
        raise SystemExit("usage: python -m jarvis.training_native_export NEW_DIRECTORY")
    target=pathlib.Path(sys.argv[1])
    meta,raw=reproduce()
    target.mkdir(parents=True,exist_ok=False)
    (target/"weights.f32").write_bytes(raw)
    (target/"manifest.json").write_text(json.dumps(meta,sort_keys=True,indent=2),encoding="utf-8")
