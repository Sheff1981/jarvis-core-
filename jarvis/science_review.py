"""Offline audit of the science-v1 preview. Never authorizes training."""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

# Independent expected answers, keyed by fully matched prompt, not supplied answer.
RULES = {
    'language': (r'Запишите номер раздела (\d+) по-английски с цифрой\.', r'Write the label for section (\d+) in Russian using digits\.', lambda n,l: f'Section {n}' if l=='ru' else f'Раздел {n}'),
    'calculus': (r'Найдите производную (\d+)x²\.', r'Differentiate (\d+)x²\.', lambda n,l: f'{2*n}x'),
    'geometry': (r'Периметр квадрата со стороной (\d+) см\?', r'Perimeter of a square of side (\d+) cm\?', lambda n,l: f'{4*n} '+('см' if l=='ru' else 'cm')),
    'trigonometry': (r'Найдите (\d+)·cos\(0\)\.', r'Evaluate (\d+)·cos\(0\)\.', lambda n,l: str(n)),
    'physics': (r'Длительность (\d+) минут в секундах\?', r'Convert (\d+) minutes to seconds\.', lambda n,l: f'{60*n} '+('с' if l=='ru' else 's')),
    'chemistry': (r'Сколько атомов водорода в (\d+) молекулах воды\?', r'Count hydrogen atoms in (\d+) water molecules\.', lambda n,l: f'{2*n} '+('атомов H' if l=='ru' else 'H atoms')),
    'python': (r'Последний индекс списка Python длиной (\d+) при нумерации от нуля\?', r'Last zero-based index of a Python list of length (\d+)\?', lambda n,l: f'index={n-1}'),
    'logic': (r'Запишите отрицание x < (\d+) для целого x\.', r'Negate x < (\d+) for integer x\.', lambda n,l: f'x >= {n}'),
    'robotics': (r'В симуляции робот прошёл (\d+) клеток вправо от x=2\. Новая координата\?', r'A simulated robot moves (\d+) cells right from x=2\. New coordinate\?', lambda n,l: f'x={n+2}'),
    'engineering': (r'Чертёж в масштабе 1:2\. Отрезок (\d+) мм\. Реальная длина\?', r'Drawing scale 1:2\. A line measures (\d+) mm\. Actual length\?', lambda n,l: f'{2*n} '+('мм' if l=='ru' else 'mm')),
}
FIELDS = {'user_text','assistant_text','language','source_ref','group_id','digest','training_eligible','preview_split'}
SPLITS = {'train':320,'validation':40,'test':40}

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def canonical(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()

def normal(text):
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())

def audit(raw, expected_sha):
    if not isinstance(raw,bytes) or len(raw)>1024*1024 or sha(raw)!=expected_sha:
        raise ValueError('Preview pin mismatch or size limit')
    keys=set(); digests=set(); groups={}; text_splits={}; counts=Counter(); languages=Counter(); families=defaultdict(Counter)
    for line in raw.splitlines():
        row=json.loads(line)
        if not isinstance(row,dict) or set(row)!=FIELDS or canonical(row)!=line+b'\n':
            raise ValueError('Noncanonical or unexpected record')
        topic,lang,split=row['group_id'],row['language'],row['preview_split']
        if topic not in RULES or lang not in ('ru','en') or split not in SPLITS or row['training_eligible'] is not False:
            raise ValueError('Invalid family, language, split or admission')
        if row['source_ref']!='synthetic:science-v1:'+topic:
            raise ValueError('Unexpected source')
        prompt,answer=row['user_text'],row['assistant_text']
        if not isinstance(prompt,str) or not isinstance(answer,str):
            raise ValueError('Invalid text')
        ru,en,calculate=RULES[topic]
        match=re.fullmatch(ru if lang=='ru' else en,prompt)
        if not match:
            raise ValueError('Unrecognized prompt')
        n=int(match[1]); key=(topic,lang,n)
        if not 3<=n<=22 or key in keys or answer!=calculate(n,lang):
            raise ValueError('Wrong answer, duplicate or out of scope')
        digest=sha(canonical([prompt,answer]))
        if row['digest']!=digest or digest in digests:
            raise ValueError('Digest mismatch or duplicate')
        if groups.setdefault(topic,split)!=split:
            raise ValueError('Family leakage')
        for value in (prompt,answer):
            if text_splits.setdefault(normal(value),split)!=split:
                raise ValueError('Exact text leakage')
        keys.add(key); digests.add(digest); counts[split]+=1; languages[lang]+=1; families[topic][lang]+=1
    expected={(t,l,n) for t in RULES for l in ('ru','en') for n in range(3,23)}
    if keys!=expected or dict(counts)!=SPLITS:
        raise ValueError('Coverage or split count mismatch')
    return {'version':'0.3.3','preview_sha256':expected_sha,'records_verified':len(keys),'splits':dict(counts),
            'languages':dict(languages),'families':{k:dict(v) for k,v in sorted(families.items())},
            'family_splits':groups,'answer_check':'PASS','exact_split_isolation':'PASS',
            'rights_review':'pending_owner_confirmation','privacy_review':'no personal fields in recognized templates',
            'semantic_independence':'not established','training_eligible':False,'weights_trained':False}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('preview',type=Path); p.add_argument('expected_sha256'); a=p.parse_args()
    if a.preview.stat().st_size>1024*1024: raise ValueError('Preview too large')
    print(json.dumps(audit(a.preview.read_bytes(),a.expected_sha256),ensure_ascii=False,indent=2,sort_keys=True))

if __name__=='__main__': main()
