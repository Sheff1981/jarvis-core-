"""Deterministic bilingual multi-step problems, review-only (N3 v0.3.5)."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
from .science_review import canonical, normal, sha

# Four variants per family. Translations and variants must remain grouped.
CASES={
 'linear-system':[(8,13),(11,18),(14,20),(9,12)],
 'mixture':[(200,10,300,20),(150,8,350,18),(120,25,180,10),(250,12,150,20)],
 'probability':[(4,3),(5,4),(3,6),(7,2)],
 'robust-statistics':[(2,4,6,8,10,100),(3,5,7,9,11,101),(4,7,10,13,16,106),(1,3,5,7,9,99)],
 'geometry-border':[(12,8,1),(20,14,2),(15,11,2),(18,10,3)],
 'graph-path':[(3,4,2,6,10),(5,2,3,5,12),(6,3,2,4,9),(4,7,5,3,10)],
 'task-schedule':[(3,5,2),(7,4,3),(2,8,5),(6,9,4)],
 'modular':[(3,2,7),(4,3,9),(5,4,11),(7,6,13)],
 'matrix-vector':[(2,3,1,4,5,2),(3,1,-2,4,2,3),(4,-1,2,5,3,1),(-2,3,4,1,2,5)],
 'kinematics':[(2,3,4),(3,4,2),(1,6,3),(4,2,5)],
 'ideal-circuit':[(6,6,3,12),(4,4,2,12),(8,8,4,24),(12,6,2,12)],
 'bounded-queue':[(5,2,4,3),(7,3,6,2),(4,1,5,2),(8,4,7,5)],
}

def f(x): return str(Fraction(x))


def solve(group,p):
    """Return canonical result plus exact explanatory arithmetic in two languages."""
    if group=='linear-system':
        s,t=p; x=t-s; y=s-x; result=[x,y]
        q=(f'Реши систему x+y={s}, 2x+y={t}. Покажи вычитание уравнений.',f'Solve x+y={s}, 2x+y={t}. Show subtraction of equations.')
        a=(f'Вычитаем первое уравнение из второго: x={t}-{s}={x}. Подставляем: y={s}-{x}={y}. Ответ: ({x}, {y}).',f'Subtract the first equation from the second: x={t}-{s}={x}. Substitute: y={s}-{x}={y}. Answer: ({x}, {y}).')
    elif group=='mixture':
        m,c,n,d=p; sol=Fraction(m*c+n*d,100); pct=100*sol/(m+n); result=[f(sol),f(pct)]
        q=(f'Смешали {m} г раствора массовой долей {c}% и {n} г раствора долей {d}%. Без потерь найди массу растворённого вещества и итоговую долю в процентах.',f'Mix {m} g of a {c}% by mass solution and {n} g of a {d}% solution. With no losses, find solute mass and final mass percentage.')
        a=(f'Вещество: ({m}·{c}+{n}·{d})/100={f(sol)} г. Масса смеси {m+n} г, доля 100·{f(sol)}/{m+n}={f(pct)}%.',f'Solute: ({m}·{c}+{n}·{d})/100={f(sol)} g. Mixture mass {m+n} g; percentage 100·{f(sol)}/{m+n}={f(pct)}%.')
    elif group=='probability':
        r,b=p; n=r+b; prob=Fraction(r*(r-1),n*(n-1)); result=f(prob)
        q=(f'В урне {r} красных и {b} синих шаров. Наугад выбирают два без возвращения. Какова вероятность двух красных?',f'An urn holds {r} red and {b} blue balls. Two are drawn uniformly without replacement. What is the probability both are red?')
        a=(f'Первый красный: {r}/{n}, затем второй: {r-1}/{n-1}. Произведение равно {f(prob)}.',f'First red: {r}/{n}, then second red: {r-1}/{n-1}. Multiply to obtain {f(prob)}.')
    elif group=='robust-statistics':
        *v,out=p; old=Fraction(sum(v),5); new=Fraction(sum(v[:-1])+out,5); med=v[2]; result=[f(old),f(new),med]
        q=(f'Даны пять значений {v}. Замени наибольшее значение на {out}. Найди среднее до и после замены и медиану после замены.',f'Given five values {v}, replace the largest with {out}. Find the old and new means and the new median.')
        a=(f'Сумма до замены {sum(v)}, после {sum(v[:-1])+out}. Средние: {f(old)} и {f(new)}. Третье по порядку значение не меняется: медиана {med}.',f'The old sum is {sum(v)}, the new sum {sum(v[:-1])+out}. Means: {f(old)} and {f(new)}. The third ordered value is unchanged: median {med}.')
    elif group=='geometry-border':
        w,h,t=p; inner=(w-2*t)*(h-2*t); area=w*h-inner; result=area
        q=(f'Внутри прямоугольника {w}×{h} см сделана рамка шириной {t} см вдоль всех сторон. Найди площадь только рамки.',f'A {w}×{h} cm rectangle has an inward border {t} cm wide along all sides. Find just the border area.')
        a=(f'Внутренние размеры {w-2*t}×{h-2*t} см. Из внешней площади {w*h} вычитаем внутреннюю {inner}: {area} см².',f'Inner dimensions are {w-2*t}×{h-2*t} cm. Subtract inner area {inner} from outer area {w*h}: {area} cm².')
    elif group=='graph-path':
        a1,a2,b1,b2,c=p; paths={'ABD':a1+a2,'ACD':b1+b2,'AD':c}; best=min(paths,key=paths.get); result=[best,paths[best]]
        q=(f'Ориентированный граф: A→B={a1}, B→D={a2}, A→C={b1}, C→D={b2}, A→D={c}. Других рёбер нет. Найди кратчайший путь из A в D и стоимость.',f'Directed graph: A→B={a1}, B→D={a2}, A→C={b1}, C→D={b2}, A→D={c}. No other edges. Find the shortest A-to-D path and cost.')
        a=(f'Сравниваем три пути: ABD={paths["ABD"]}, ACD={paths["ACD"]}, AD={c}. Минимум: {best}, стоимость {paths[best]}.',f'Compare three paths: ABD={paths["ABD"]}, ACD={paths["ACD"]}, AD={c}. Minimum: {best}, cost {paths[best]}.')
    elif group=='task-schedule':
        a1,b,c=p; total=max(a1,b)+c; result=total
        q=(f'Задачи A и B длительностью {a1} и {b} минут начинаются одновременно. Задача C длится {c} минут и начинается только после обеих. Найди минимальное время завершения.',f'Tasks A and B take {a1} and {b} minutes and start simultaneously. Task C takes {c} minutes and waits for both. Find the earliest completion time.')
        a=(f'Обе первые задачи готовы через max({a1},{b})={max(a1,b)} мин. Добавляем C: {max(a1,b)}+{c}={total} мин.',f'Both initial tasks finish after max({a1},{b})={max(a1,b)} min. Add C: {max(a1,b)}+{c}={total} min.')
    elif group=='modular':
        a1,b,m=p; values=[x for x in range(m) if a1*x%m==b]; result=values
        q=(f'Найди все целые x от 0 до {m-1}, для которых {a1}x даёт остаток {b} при делении на {m}.',f'Find every integer x from 0 to {m-1} for which {a1}x has remainder {b} modulo {m}.')
        residues=[a1*x%m for x in range(m)]
        a=(f'Остатки для x по порядку: {residues}. Остаток {b} встречается при x={values}.',f'Remainders in x order: {residues}. Remainder {b} occurs at x={values}.')
    elif group=='matrix-vector':
        a1,b,c,d,x,y=p; u=a1*x+b*y; v=c*x+d*y; result=[u,v]
        q=(f'Умножь матрицу [[{a1},{b}],[{c},{d}]] на вектор-столбец [{x},{y}]. Покажи оба скалярных произведения.',f'Multiply matrix [[{a1},{b}],[{c},{d}]] by column vector [{x},{y}]. Show both dot products.')
        a=(f'Первая строка: ({a1})·{x}+({b})·{y}={u}. Вторая: ({c})·{x}+({d})·{y}={v}. Ответ [{u},{v}].',f'First row: ({a1})·{x}+({b})·{y}={u}. Second: ({c})·{x}+({d})·{y}={v}. Answer [{u},{v}].')
    elif group=='kinematics':
        acc,t,u=p; speed=acc*t; s1=Fraction(acc*t*t,2); s2=speed*u; result=[speed,f(s1+s2)]
        q=(f'Тело из покоя движется прямолинейно с ускорением {acc} м/с² в течение {t} с, затем ещё {u} с с достигнутой постоянной скоростью. Найди конечную скорость и полный путь.',f'An object starts from rest and accelerates along a straight line at {acc} m/s² for {t} s, then continues at the attained constant speed for {u} s. Find final speed and total distance.')
        a=(f'Скорость {acc}·{t}={speed} м/с. Первый путь a·t²/2={f(s1)} м, второй {speed}·{u}={s2} м. Всего {f(s1+s2)} м.',f'Speed {acc}·{t}={speed} m/s. First distance a·t²/2={f(s1)} m, second {speed}·{u}={s2} m. Total {f(s1+s2)} m.')
    elif group=='ideal-circuit':
        r1,r2,r3,v=p; parallel=Fraction(r1*r2,r1+r2); total=parallel+r3; current=Fraction(v,1)/total; result=[f(total),f(current)]
        q=(f'В идеальной учебной цепи резисторы {r1} и {r2} Ом соединены параллельно, затем последовательно с {r3} Ом. Источник {v} В. Найди эквивалентное сопротивление и ток источника.',f'In an ideal textbook circuit, {r1} and {r2} ohm resistors are in parallel, then in series with {r3} ohms. Source voltage {v} V. Find equivalent resistance and source current.')
        a=(f'Параллельная ветвь: {r1}·{r2}/({r1}+{r2})={f(parallel)} Ом. Полное R={f(total)} Ом, I={v}/({f(total)})={f(current)} А.',f'Parallel part: {r1}·{r2}/({r1}+{r2})={f(parallel)} ohms. Total R={f(total)} ohms, I={v}/({f(total)})={f(current)} A.')
    elif group=='bounded-queue':
        cap,start,arrive,remove=p; accepted=min(cap-start,arrive); rejected=arrive-accepted; final=start+accepted-min(start+accepted,remove); result=[accepted,rejected,final]
        q=(f'Очередь вместимости {cap} содержит {start} элементов. Сначала приходят {arrive} новых, лишние отклоняются. Затем обслуживается до {remove} элементов. Найди принято, отклонено и осталось.',f'A queue with capacity {cap} holds {start} items. First {arrive} arrive, and overflow is rejected. Then up to {remove} items are served. Find accepted, rejected and remaining counts.')
        a=(f'Свободно {cap-start} мест, принято {accepted}, отклонено {rejected}. После обслуживания осталось {final}.',f'There are {cap-start} free slots; accepted {accepted}, rejected {rejected}. After service {final} remain.')
    else: raise ValueError('Unknown reasoning family')
    return result,q,a


def preview(existing=()):
    prior={normal(r[k]) for r in existing for k in ('user_text','assistant_text')}; rows=[]; seen=set()
    for group,variants in CASES.items():
        for i,p in enumerate(variants,1):
            value,q,a=solve(group,p)
            for j,lang in enumerate(('ru','en')):
                prompt,answer=q[j],a[j]
                if normal(prompt) in prior or normal(answer) in prior or normal(prompt) in seen: raise ValueError('Exact text overlap')
                seen.add(normal(prompt))
                rows.append(dict(group_id='science-v3:'+group,case_id=f'{group}:{i}',source_ref='synthetic:science-v3:'+group,language=lang,user_text=prompt,assistant_text=answer,digest=sha(canonical([prompt,answer])),reference_result=value,training_eligible=False,review_status='pending',preview_split='unassigned'))
    return rows


def main():
    from .science_admission import PREVIEW_SHA
    from .science_review import audit
    from .science_concept_review import review
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('destination',type=Path)
    p.add_argument('--science-v1',type=Path,required=True); p.add_argument('--science-v2',type=Path,required=True); a=p.parse_args()
    if any(x.stat().st_size>1024*1024 for x in (a.science_v1,a.science_v2)): raise ValueError('Preview too large')
    first=a.science_v1.read_bytes(); second=a.science_v2.read_bytes(); audit(first,PREVIEW_SHA)
    reviewed,_=review(second)
    existing=[json.loads(line) for raw in (first,second) for line in raw.splitlines()]+reviewed
    data=b''.join(map(canonical,preview(existing)))
    with a.destination.open('xb') as fobj: fobj.write(data)

if __name__=='__main__': main()
