"""Original bilingual synthetic pilot for review only. No DB writes or grants."""
from .dataset_factory import _hash, _json, _partition

# Each template is one family, including both translations and all variants.
def _examples(n):
    yield "language", f"Запишите номер раздела {n} по-английски с цифрой.", \
        f"Write the label for section {n} in Russian using digits.", f"Section {n}", f"Раздел {n}"
    yield "calculus", f"Найдите производную {n}x².", f"Differentiate {n}x².", f"{2*n}x", f"{2*n}x"
    yield "geometry", f"Периметр квадрата со стороной {n} см?", \
        f"Perimeter of a square of side {n} cm?", f"{4*n} см", f"{4*n} cm"
    yield "trigonometry", f"Найдите {n}·cos(0).", f"Evaluate {n}·cos(0).", str(n), str(n)
    yield "physics", f"Длительность {n} минут в секундах?", \
        f"Convert {n} minutes to seconds.", f"{60*n} с", f"{60*n} s"
    yield "chemistry", f"Сколько атомов водорода в {n} молекулах воды?", \
        f"Count hydrogen atoms in {n} water molecules.", f"{2*n} атомов H", f"{2*n} H atoms"
    yield "python", f"Последний индекс списка Python длиной {n} при нумерации от нуля?", \
        f"Last zero-based index of a Python list of length {n}?", f"index={n-1}", f"index={n-1}"
    yield "logic", f"Запишите отрицание x < {n} для целого x.", \
        f"Negate x < {n} for integer x.", f"x >= {n}", f"x >= {n}"
    yield "robotics", f"В симуляции робот прошёл {n} клеток вправо от x=2. Новая координата?", \
        f"A simulated robot moves {n} cells right from x=2. New coordinate?", f"x={n+2}", f"x={n+2}"
    yield "engineering", f"Чертёж в масштабе 1:2. Отрезок {n} мм. Реальная длина?", \
        f"Drawing scale 1:2. A line measures {n} mm. Actual length?", f"{2*n} мм", f"{2*n} mm"


def preview():
    rows = []
    for n in range(3, 23):
        for topic, ru, en, a, b in _examples(n):
            for lang, prompt, answer in (("ru", ru, a), ("en", en, b)):
                rows.append(dict(user_text=prompt, assistant_text=answer, language=lang,
                                 source_ref="synthetic:science-v1:" + topic, group_id=topic,
                                 digest=_hash(_json([prompt, answer])), training_eligible=False))
    return _partition(rows)
