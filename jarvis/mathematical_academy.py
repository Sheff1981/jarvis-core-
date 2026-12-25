"""Bilingual synthetic mathematics exercises with exact reference answers."""
from fractions import Fraction
from random import Random
from hashlib import sha256

def generate_advanced(count=1000, seed=20261225):
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("Invalid count")
    rng = Random(seed)
    seen = set()
    rows = []
    while len(rows) < count:
        a,b,c,d = [rng.randint(1,100) for _ in range(4)]
        topic = rng.randrange(6)
        if topic == 0:
            name = "linear_algebra"
            ru = f"Найдите определитель матрицы [[{a},{b}],[{c},{d}]]."
            en = f"Find the determinant of [[{a},{b}],[{c},{d}]]."
            answer = str(a*d-b*c)
        elif topic == 1:
            name = "solid_geometry"
            ru = f"Найдите объём прямоугольного параллелепипеда со сторонами {a}, {b}, {c}."
            en = f"Find the volume of a cuboid with sides {a}, {b}, {c}."
            answer = str(a*b*c)
        elif topic == 2:
            name = "calculus"
            ru = f"Вычислите интеграл {a}x^{b%5} от 0 до {c}."
            en = f"Integrate {a}x^{b%5} from 0 to {c}."
            answer = str(Fraction(a*c**(b%5+1),b%5+1))
        elif topic == 3:
            name = "probability"
            ru = f"В урне {a} белых и {b} чёрных шаров. Вероятность извлечь белый шар?"
            en = f"An urn has {a} white and {b} black balls. Probability of drawing white?"
            answer = str(Fraction(a,a+b))
        elif topic == 4:
            name = "trigonometry"
            ru = f"Прямоугольный треугольник имеет катеты {3*a} и {4*a}. Найдите синус угла напротив меньшего катета."
            en = f"A right triangle has legs {3*a} and {4*a}. Find the sine opposite the shorter leg."
            answer = "3/5"
        else:
            name = "logic"
            ru = f"Истинно ли высказывание ({a} < {b}) И ({c} < {d})? Ответ: 1 или 0."
            en = f"Is ({a} < {b}) AND ({c} < {d}) true? Answer 1 or 0."
            answer = str(int(a<b and c<d))
        key = sha256(en.encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        bucket = int(key[:8],16)%100
        split = "train" if bucket<80 else "validation" if bucket<90 else "test"
        rows.append(dict(id=key,topic=name,prompt_ru=ru,prompt_en=en,answer=answer,split=split))
    return rows
