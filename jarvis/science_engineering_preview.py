"""Deterministic review-only engineering exercises; never grants training rights."""
import json
from fractions import Fraction

def preview():
    rows = []
    for i in range(1, 17):
        cases = [
            ("energy", f"Тело массой {2*i} кг движется со скоростью 3 м/с. Найди кинетическую энергию в Дж.", f"A {2*i} kg body moves at 3 m/s. Find kinetic energy in J.", Fraction(2*i*9,2), "E = m*v^2/2"),
            ("flow", f"Через трубу проходит {6*i} л за 3 мин. Найди средний расход в л/мин.", f"A pipe carries {6*i} L in 3 min. Find average flow in L/min.", Fraction(6*i,3), "Q = V/t"),
            ("density", f"Масса образца {12*i} г, объём 4 см³. Найди плотность в г/см³.", f"A sample has mass {12*i} g and volume 4 cm³. Find density in g/cm³.", Fraction(12*i,4), "rho = m/V"),
            ("scale", f"На чертеже масштаба 1:5 длина {2*i} мм. Найди реальную длину в мм.", f"A 1:5 scale drawing shows length {2*i} mm. Find actual length in mm.", Fraction(10*i), "L = 5*l"),
        ]
        for family, ru, en, result, formula in cases:
            for lang, question in (("ru",ru),("en",en)):
                rows.append(dict(group_id="engineering-preview:"+family, variant=i, language=lang, user_text=question, assistant_text=f"{formula} = {result}", training_eligible=False, review_status="pending", preview_split="unassigned"))
    return rows

if __name__ == "__main__":
    for row in preview():
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
