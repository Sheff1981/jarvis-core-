"""Original bilingual conceptual seeds; review-only, no corpus grants."""
import argparse
import json
from pathlib import Path
from .science_review import canonical, normal, sha

# Distinct concepts, not additional numeric substitutions of science-v1.
SEEDS = (
 ('algebra','Почему при умножении неравенства на отрицательное число знак меняется?','Порядок чисел на числовой прямой обращается при умножении на отрицательный множитель.','Why does multiplying an inequality by a negative number reverse its sign?','Multiplication by a negative factor reverses the order on the number line.'),
 ('probability','Что означает независимость двух событий?','Вероятность их совместного наступления равна произведению их вероятностей.','What does independence of two events mean?','Their joint probability equals the product of their individual probabilities.'),
 ('statistics','Почему медиана менее чувствительна к выбросам, чем среднее?','Медиана зависит от порядка значений, а не от величины каждого крайнего значения.','Why is the median less sensitive to outliers than the mean?','The median depends on rank rather than the magnitude of every extreme value.'),
 ('linear-algebra','Что означает линейная зависимость векторов?','Существует их линейная комбинация с не всеми нулевыми коэффициентами, равная нулевому вектору.','What does linear dependence of vectors mean?','A linear combination with coefficients not all zero equals the zero vector.'),
 ('mechanics','Чем масса отличается от веса?','Масса характеризует инертность тела, а вес — силу действия тела на опору или подвес.','How does mass differ from weight in the support-force convention?','Mass measures inertia; weight is the force a body exerts on its support or suspension.'),
 ('thermodynamics','Почему тепло самопроизвольно передаётся от более горячего тела к холодному?','Такое направление теплопередачи увеличивает суммарную энтропию изолированной системы.','Why does heat spontaneously flow from a hotter body to a colder one?','That direction increases the total entropy of an isolated system.'),
 ('optics','Почему луч преломляется на границе двух прозрачных сред?','Его скорость меняется в другой среде, и при наклонном падении меняется направление распространения.','Why does light refract at a boundary between transparent media?','Its speed changes in the other medium, changing direction at oblique incidence.'),
 ('chemistry-bond','Чем ковалентная связь отличается от ионной в простой модели?','Ковалентная связь связана с общими электронными парами, ионная — с электростатическим притяжением противоположно заряженных ионов.','How do covalent and ionic bonds differ in a simple model?','Covalent bonds involve shared electron pairs; ionic bonds involve attraction between oppositely charged ions.'),
 ('biology-cell','Какова роль рибосом в клетке?','Рибосомы синтезируют белки по последовательности кодонов матричной РНК.','What is the role of ribosomes in a cell?','Ribosomes synthesize proteins according to the codon sequence of messenger RNA.'),
 ('ecology','Почему пищевые цепи обычно ограничены по длине?','На каждом трофическом уровне часть энергии расходуется и рассеивается, поэтому следующим уровням доступно меньше энергии.','Why are food chains usually limited in length?','Energy is used and dissipated at each trophic level, leaving less available for subsequent levels.'),
 ('computer-memory','Зачем компьютеру кэш между процессором и оперативной памятью?','Он сокращает среднее время доступа к часто или недавно используемым данным.','Why does a computer use a cache between the processor and main memory?','It reduces average access time for frequently or recently used data.'),
 ('algorithms','Почему бинарный поиск требует упорядоченных данных?','Сравнение с серединой должно однозначно исключать одну половину оставшегося диапазона.','Why does binary search require ordered data?','Comparing with the midpoint must safely eliminate one half of the remaining range.'),
 ('python-mutability','Почему изменение списка внутри функции Python может быть видно вызывающему коду?','Параметр может ссылаться на тот же изменяемый объект списка.','Why can mutating a list inside a Python function affect the caller?','The parameter can reference the same mutable list object.'),
 ('databases','Зачем при переводе между счетами нужна атомарная транзакция?','Списание и зачисление должны выполняться вместе либо оба отменяться.','Why does a transfer between accounts require an atomic transaction?','The debit and credit must both take effect or both be rolled back.'),
 ('logic-implication','Почему из утверждения «если A, то B» и истинности B не следует истинность A?','B может быть истинно по другой причине; обратная импликация не задана.','Why does B being true not establish A given that A implies B?','B may be true for another reason; the converse implication was not given.'),
 ('robot-control','Зачем роботу обратная связь при движении к заданной позиции?','Измерение фактического положения позволяет корректировать ошибку относительно цели.','Why does a robot need feedback when moving toward a target position?','Measuring actual position enables correction of the error relative to the target.'),
 ('engineering-material','Чем упругая деформация отличается от пластической?','Упругая исчезает после снятия нагрузки, пластическая оставляет остаточное изменение формы.','How does elastic deformation differ from plastic deformation?','Elastic deformation recovers after unloading; plastic deformation leaves a permanent change in shape.'),
 ('electronics','Для чего нужен резистор последовательно со светодиодом в простой цепи постоянного тока?','Чтобы ограничить ток через светодиод при заданном источнике напряжения.','Why is a resistor placed in series with an LED in a simple DC circuit?','It limits current through the LED for a given voltage source.'),
 ('astronomy','Почему видимая форма освещённой части Луны меняется в течение месяца?','Меняется взаимное положение Солнца, Земли и Луны, поэтому мы видим разную долю освещённой полусферы.','Why does the visible illuminated part of the Moon change through the month?','The relative positions of the Sun, Earth and Moon change, revealing different fractions of the illuminated hemisphere.'),
 ('linguistics','Чем омоним отличается от синонима?','Омонимы совпадают по форме при разных значениях, синонимы близки по значению.','How does a homonym differ from a synonym?','Homonyms share a form but have different meanings; synonyms have similar meanings.'),
)


def preview(existing):
    seen={normal(r[k]) for r in existing for k in ('user_text','assistant_text')}
    result=[]
    unique=set()
    for group,ru_q,ru_a,en_q,en_a in SEEDS:
        for lang,q,a in (('ru',ru_q,ru_a),('en',en_q,en_a)):
            if normal(q) in seen or normal(a) in seen or normal(q) in unique:
                raise ValueError('Exact text overlap')
            unique.add(normal(q))
            result.append(dict(group_id='science-v2:'+group,source_ref='synthetic:science-v2:'+group,language=lang,
                               user_text=q,assistant_text=a,digest=sha(canonical([q,a])),training_eligible=False,
                               review_status='pending',preview_split='unassigned'))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('existing',type=Path); p.add_argument('destination',type=Path); a=p.parse_args()
    if a.existing.stat().st_size>1024*1024: raise ValueError('Preview too large')
    raw=a.existing.read_bytes()
    from .science_admission import PREVIEW_SHA
    from .science_review import audit
    audit(raw,PREVIEW_SHA)
    rows=preview([json.loads(l) for l in raw.splitlines()])
    with a.destination.open('xb') as f: f.write(b''.join(map(canonical,rows)))

if __name__=='__main__': main()
