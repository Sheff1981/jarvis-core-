"""Admit an exact, owner-approved science preview into an isolated corpus.

The original validation/test families are never granted training rights. The
existing dataset factory further subdivides the permitted train families.
No live database, automatic authorization, weight training or model activation.
"""
import argparse
import json
from pathlib import Path
import shutil

from .science_review import audit, canonical, normal, sha
from .dialogue_corpus import DialogueCorpus, dialogue_digest
from .dataset_factory import export_dataset
from .native_dataset import build

PREVIEW_SHA = 'c8d05a4a3c22983679a23253db4bc2c6457e8803963d18145f570014b2dce1eb'
GRANT_ID = 'owner-science-v1-train-2026-12-25'
LICENSE = 'LicenseRef-Owner-Training-Grant'


def admit(raw, destination, *, owner_grant, acquired_at):
    if owner_grant != GRANT_ID or acquired_at != '2026-12-25':
        raise PermissionError('Explicit scope-specific owner grant required')
    audit(raw, PREVIEW_SHA)
    rows = [json.loads(line) for line in raw.splitlines()]
    permitted = [r for r in rows if r['preview_split'] == 'train']
    held = [r for r in rows if r['preview_split'] != 'train']
    target = Path(destination)
    target.mkdir(mode=0o700)  # exclusive; prevents destructive overwrite
    try:
        db = DialogueCorpus(target / 'corpus.sqlite3')
        for row in permitted:
            q, a = row['user_text'], row['assistant_text']
            digest = dialogue_digest(q, a)
            if not db.submit(q, a, source='curated', consent=True) or not db.review(digest, approved=True):
                raise ValueError('Duplicate or failed review')
            db.authorize_training(digest, license_id=LICENSE, source_ref=row['source_ref'],
                                  group_id=row['group_id'], acquired_at=acquired_at,
                                  reviewed_by=GRANT_ID, rights_confirmed=True, privacy_reviewed=True)
        granted = db.training_rows()
        if len(granted) != 320 or {r['digest'] for r in granted} != {dialogue_digest(r['user_text'],r['assistant_text']) for r in permitted}:
            raise ValueError('Unexpected grant coverage')
        dataset = export_dataset(target / 'corpus.sqlite3', target / 'dataset')
        held_text = {normal(r[k]) for r in held for k in ('user_text','assistant_text')}
        held_groups = {r['group_id'] for r in held}
        provenance = [json.loads(l) for l in (target/'dataset'/'provenance.jsonl').read_bytes().splitlines()]
        if held_groups.intersection(r['group_id'] for r in provenance):
            raise ValueError('Original holdout family leakage')
        for split in ('train','validation','test'):
            for line in (target/'dataset'/f'{split}.jsonl').read_bytes().splitlines():
                if any(normal(m['content']) in held_text for m in json.loads(line)['messages']):
                    raise ValueError('Original holdout exact text leakage')
        tokenized = build(target / 'dataset', dataset['dataset_sha256'], target / 'native')
        held_bytes = b''.join(canonical(r) for r in held)
        (target/'external-holdout.jsonl').write_bytes(held_bytes)
        receipt = {'version':'0.3.4','grant_id':GRANT_ID,'license_id':LICENSE,'preview_sha256':PREVIEW_SHA,
                   'grant_scope':'science-v1 original preview train only','granted_records':len(granted),
                   'external_holdout_records':len(held),'external_holdout_sha256':sha(held_bytes),
                   'dataset_sha256':dataset['dataset_sha256'],'native_stats':tokenized['stats'],
                   'native_files':tokenized['files'],'bpe_size':tokenized['bpe_size'],
                   'weights_trained':False,'semantic_independence':'not established',
                   'acquired_at':acquired_at}
        (target/'admission.json').write_bytes(canonical(receipt))
        return receipt
    except BaseException:
        shutil.rmtree(target)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('preview',type=Path); p.add_argument('destination',type=Path)
    p.add_argument('--owner-grant',required=True); p.add_argument('--acquired-at',required=True)
    a=p.parse_args()
    if a.preview.stat().st_size>1024*1024: raise ValueError('Preview too large')
    print(json.dumps(admit(a.preview.read_bytes(),a.destination,owner_grant=a.owner_grant,acquired_at=a.acquired_at),ensure_ascii=False,indent=2))

if __name__=='__main__': main()
