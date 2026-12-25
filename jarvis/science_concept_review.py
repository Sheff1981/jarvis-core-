"""Content review of the exact science-v2 preview; no admission or training."""
import argparse
import json
from pathlib import Path
from .science_review import canonical, normal, sha

PREVIEW_SHA = 'd25b63ae05e1ee47f64d97eaf6bdfda4b32803ca33017afd61f1915ffc84ffae'
# Item-level technical review notes; this is assistant review, not expert certification.
NOTES = {
 'algebra':'Order reversal for multiplication by a negative scalar.',
 'probability':'Product condition is the definition of event independence.',
 'statistics':'Rank dependence explains resistance to extreme magnitudes, not immunity to all contamination.',
 'linear-algebra':'Nontrivial zero linear combination is the definition.',
 'mechanics':'Specify support-force convention in both languages to eliminate weight/gravity ambiguity.',
 'thermodynamics':'Specify isolated pair and a nonzero spontaneous heat flow.',
 'optics':'Specify unequal refractive indices and oblique transmission.',
 'chemistry-bond':'Simple bonding models, not a sharp physical boundary.',
 'biology-cell':'Translation of mRNA codons into a polypeptide.',
 'ecology':'Energy transfer efficiency explains the general limitation.',
 'computer-memory':'Cache exploits spatial/temporal locality; average, not universal, speed gain.',
 'algorithms':'Specify ordered sequence and target search, not every monotone predicate application.',
 'python-mutability':'Aliasing of a mutable list, not variable rebinding.',
 'databases':'Atomicity is all-or-nothing; isolation is a separate property.',
 'logic-implication':'Affirming the consequent is invalid absent converse.',
 'robot-control':'Feedback measures state for error correction; not a guarantee of stability.',
 'engineering-material':'Elastic recovery versus permanent strain after unloading.',
 'electronics':'Current limiting in an elementary DC circuit.',
 'astronomy':'Changing Sun-Earth-Moon geometry, not Earth shadow.',
 'linguistics':'Basic contrast of shared form versus related meaning.',
}
REVISIONS = {
 'mechanics': ('Чем масса отличается от веса в определении веса как силы, действующей на опору или подвес?','Масса характеризует инертность тела. Вес в этом определении — сила, с которой тело действует на опору или подвес.','How does mass differ from weight in the support-force convention?','Mass measures inertia. Under this convention, weight is the force a body exerts on its support or suspension.'),
 'thermodynamics': ('Почему при тепловом контакте двух тел в изолированной системе тепло самопроизвольно передаётся от более горячего тела к холодному?','При ненулевом переносе тепла от горячего тела к холодному суммарная энтропия изолированной системы возрастает.','Why does heat spontaneously flow from a hotter body to a colder one when the two bodies form an isolated system?','A nonzero spontaneous transfer of heat from the hotter body to the colder one increases the total entropy of the isolated system.'),
 'optics': ('Почему при наклонном прохождении светового луча через границу сред с разными показателями преломления меняется его направление?','Фазовая скорость света в средах различна. Для проходящего луча направление на границе определяется законом Снеллиуса.','Why does a transmitted light ray change direction at oblique incidence between media with different refractive indices?','The phase speeds differ, and Snell’s law determines the direction of the transmitted ray.'),
 'algorithms': ('Почему поиск заданного значения методом бинарного поиска в массиве требует упорядоченных элементов?','Сравнение с серединой упорядоченного массива позволяет исключить часть диапазона, в которой искомого значения быть не может.','Why does binary search for a target value in an array require sorted elements?','Comparing with the middle element of a sorted array lets the algorithm discard the part of the range that cannot contain the target.'),
}


def review(raw):
    if not isinstance(raw,bytes) or sha(raw)!=PREVIEW_SHA: raise ValueError('Concept preview pin mismatch')
    candidates=[]; notes=[]; keys=set(); texts=set()
    for line in raw.splitlines():
        r=json.loads(line); group=r['group_id'].removeprefix('science-v2:'); lang=r['language']; key=(group,lang)
        if canonical(r)!=line+b'\n' or group not in NOTES or lang not in ('ru','en') or key in keys or r['training_eligible'] is not False or r['review_status']!='pending' or r['preview_split']!='unassigned': raise ValueError('Invalid preview record')
        if r['digest']!=sha(canonical([r['user_text'],r['assistant_text']])): raise ValueError('Digest mismatch')
        keys.add(key); c=dict(r); c['original_digest']=r['digest']; c['review_status']='assistant_reviewed_pending_owner'; c['review_version']='0.3.5'
        changed=group in REVISIONS
        if changed:
            q,a=REVISIONS[group][0:2] if lang=='ru' else REVISIONS[group][2:4]
            c.update(user_text=q,assistant_text=a,digest=sha(canonical([q,a])),source_ref='synthetic:science-v2-reviewed:'+group)
        if normal(c['user_text']) in texts: raise ValueError('Duplicate prompt')
        texts.add(normal(c['user_text'])); candidates.append(c)
        notes.append(dict(group_id=r['group_id'],language=lang,original_digest=r['digest'],candidate_digest=c['digest'],decision='refined' if changed else 'retained',note=NOTES[group]))
    if keys!={(g,l) for g in NOTES for l in ('ru','en')}: raise ValueError('Missing conceptual pair')
    return candidates,{'version':'0.3.5','source_sha256':PREVIEW_SHA,'reviewed_records':len(candidates),'retained_records':sum(n['decision']=='retained' for n in notes),'refined_records':sum(n['decision']=='refined' for n in notes),'review_method':'assistant technical review; no independent expert certification','training_eligible':False,'decisions':notes}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('source',type=Path); p.add_argument('destination',type=Path); a=p.parse_args()
    if a.source.stat().st_size>1024*1024: raise ValueError('Preview too large')
    rows,report=review(a.source.read_bytes()); a.destination.mkdir(mode=0o700)
    (a.destination/'concepts-reviewed.jsonl').write_bytes(b''.join(map(canonical,rows)))
    (a.destination/'concept-review.json').write_bytes(canonical(report))

if __name__=='__main__': main()
