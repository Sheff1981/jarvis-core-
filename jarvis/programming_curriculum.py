"""Original, nonpersonal Python teaching material; no model execution or training.

Only fixed, locally authored reference solutions are run. Generated learner code
must never be passed to the existing practice runner as an untrusted program.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from unicodedata import normalize
from dataclasses import dataclass

from jarvis.dialogue_corpus import DialogueCorpus, dialogue_digest
from jarvis.dataset_factory import export_dataset, verify_dataset
from jarvis.python_practice_runner import PythonPracticeRunner


@dataclass(frozen=True)
class Lesson:
    id: str
    task: str
    explanation: str
    code: str
    cases: tuple

    @property
    def answer(self):
        return self.explanation + "\n\n```python\n" + self.code + "```"


def lesson(id_, task, explanation, code, cases):
    return Lesson(id_, task, explanation, code.strip() + "\n", tuple(cases))


LESSONS = (
    lesson("clamp", "Напиши функцию clamp(value, lower, upper), ограничивающую число диапазоном. При lower > upper выдай ValueError.",
           "Сначала проверяем корректность границ. max выбирает нижнюю границу, min ограничивает результат сверху.",
           """def clamp(value, lower, upper):
    if lower > upper:
        raise ValueError("invalid bounds")
    return min(max(value, lower), upper)""",
           ("self.assertEqual(clamp(8, 1, 5), 5)", "self.assertEqual(clamp(-2, 1, 5), 1)",
            "self.assertEqual(clamp(3, 1, 5), 3)", "with self.assertRaises(ValueError): clamp(3, 5, 1)")),
    lesson("mean", "Реализуй mean(values): среднее арифметическое непустого списка; для пустого верни None.",
           "Среднее — сумма, делённая на количество элементов. Пустой список обрабатываем отдельно, избегая деления на ноль.",
           """def mean(values):
    return sum(values) / len(values) if values else None""",
           ("self.assertEqual(mean([2, 4, 9]), 5.0)", "self.assertIsNone(mean([]))", "self.assertEqual(mean([-2, 2]), 0.0)")),
    lesson("dedupe", "Напиши unique_ordered(values) для списка хешируемых значений: удали повторы, сохрани порядок первого появления.",
           "Множество хранит уже встреченные значения, список сохраняет порядок. В среднем время линейно.",
           """def unique_ordered(values):
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result""",
           ("self.assertEqual(unique_ordered([3,1,3,2,1]), [3,1,2])", "self.assertEqual(unique_ordered([]), [])",
            "self.assertEqual(unique_ordered(['a','a','b']), ['a','b'])")),
    lesson("frequency", "Реализуй frequencies(text), подсчитывающую частоту символов строки с учётом регистра.",
           "Словарь сопоставляет символу счётчик. get возвращает ноль для ещё не встреченного ключа.",
           """def frequencies(text):
    counts = {}
    for char in text:
        counts[char] = counts.get(char, 0) + 1
    return counts""",
           ("self.assertEqual(frequencies('АаА'), {'А':2,'а':1})", "self.assertEqual(frequencies(''), {})",
            "self.assertEqual(frequencies('xyx'), {'x':2,'y':1})")),
    lesson("even", "Напиши even_squares(values), возвращающую квадраты только чётных целых чисел из списка в прежнем порядке.",
           "Остаток от деления на два равен нулю для чётного числа. Генератор списка одновременно отбирает и преобразует значения.",
           """def even_squares(values):
    return [n * n for n in values if n % 2 == 0]""",
           ("self.assertEqual(even_squares([-4,3,2,0]), [16,4,0])", "self.assertEqual(even_squares([1,3]), [])",
            "self.assertEqual(even_squares([]), [])")),
    lesson("safe-int", "Создай parse_int(text, default=None), возвращающую целое число либо default при ValueError или TypeError.",
           "Обрабатываем только ожидаемые исключения преобразования. Другие ошибки не скрываем широким except.",
           """def parse_int(text, default=None):
    try:
        return int(text)
    except (ValueError, TypeError):
        return default""",
           ("self.assertEqual(parse_int('  -12 '), -12)", "self.assertIsNone(parse_int('abc'))",
            "self.assertEqual(parse_int(None, 7), 7)")),
    lesson("binary-search", "Реализуй locate(sorted_values, target): бинарный поиск индекса в отсортированном списке уникальных значений; при отсутствии верни -1.",
           "На каждом шаге сокращается полуинтервал поиска. Сравнение со средним элементом исключает половину кандидатов.",
           """def locate(sorted_values, target):
    lo, hi = 0, len(sorted_values)
    while lo < hi:
        mid = (lo + hi) // 2
        value = sorted_values[mid]
        if value == target:
            return mid
        if value < target:
            lo = mid + 1
        else:
            hi = mid
    return -1""",
           ("self.assertEqual(locate([2,5,8,11],11), 3)", "self.assertEqual(locate([2,5,8],7), -1)",
            "self.assertEqual(locate([],3), -1)", "self.assertEqual(locate([4],4), 0)")),
    lesson("merge-counts", "Реализуй merge_counts(left, right): сложи значения общих ключей двух словарей чисел, не меняя исходники.",
           "Копирование первого словаря позволяет обновлять результат без мутации аргументов.",
           """def merge_counts(left, right):
    result = dict(left)
    for key, value in right.items():
        result[key] = result.get(key, 0) + value
    return result""",
           ("self.assertEqual(merge_counts({'a':2},{'a':3,'b':4}), {'a':5,'b':4})",
            "self.assertEqual(merge_counts({},{}), {})", "a={'x':1}; merge_counts(a,{'x':2}); self.assertEqual(a,{'x':1})")),
    lesson("chunk", "Раздели список на последовательные блоки размера size функцией chunks(values, size). size должен быть положительным целым.",
           "Шаг range задаёт начало каждого блока; срез корректно возвращает укороченный последний блок.",
           """def chunks(values, size):
    if type(size) is not int or size <= 0:
        raise ValueError("positive integer required")
    return [values[i:i+size] for i in range(0, len(values), size)]""",
           ("self.assertEqual(chunks([1,2,3,4,5],2), [[1,2],[3,4],[5]])", "self.assertEqual(chunks([],3), [])",
            "with self.assertRaises(ValueError): chunks([1],0)", "with self.assertRaises(ValueError): chunks([1],True)")),
    lesson("palindrome", "Реализуй is_palindrome(text): сравнивай только буквы и цифры, игнорируя регистр, включая кириллицу.",
           "casefold нормализует регистр; isalnum исключает пунктуацию. Сравниваем строку с обратным порядком символов.",
           """def is_palindrome(text):
    cleaned = ''.join(c for c in text.casefold() if c.isalnum())
    return cleaned == cleaned[::-1]""",
           ("self.assertTrue(is_palindrome('А роза упала на лапу Азора'))", "self.assertFalse(is_palindrome('кот'))",
            "self.assertTrue(is_palindrome(''))")),
    lesson("sort-records", "Напиши order_records(records): отсортируй пары (имя, балл) по убыванию балла и по имени при равенстве.",
           "Ключ сортировки — кортеж. Отрицательный балл задаёт обратный порядок только для первого поля.",
           """def order_records(records):
    return sorted(records, key=lambda row: (-row[1], row[0]))""",
           ("self.assertEqual(order_records([('b',2),('a',2),('c',3)]), [('c',3),('a',2),('b',2)])",
            "self.assertEqual(order_records([]), [])", "a=[('b',1),('a',2)]; order_records(a); self.assertEqual(a,[('b',1),('a',2)])")),
    lesson("running-total", "Напиши prefix_sums(values): список накопленных сумм чисел, включая текущий элемент.",
           "Храним текущую сумму и дописываем её после каждого числа. Не пересчитываем весь префикс.",
           """def prefix_sums(values):
    total = 0
    result = []
    for value in values:
        total += value
        result.append(total)
    return result""",
           ("self.assertEqual(prefix_sums([3,-1,5]), [3,2,7])", "self.assertEqual(prefix_sums([]), [])",
            "self.assertEqual(prefix_sums([0,0]), [0,0])")),
    lesson("matrix", "Реализуй transpose(matrix) для прямоугольной матрицы как список списков. Пустая матрица даёт []; неровные строки запрещены.",
           "Проверяем одинаковую длину строк, затем собираем столбцы через zip. Без проверки zip молча обрезает неровную матрицу.",
           """def transpose(matrix):
    if not matrix:
        return []
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ValueError("ragged matrix")
    return [list(col) for col in zip(*matrix)]""",
           ("self.assertEqual(transpose([[1,2,3],[4,5,6]]), [[1,4],[2,5],[3,6]])", "self.assertEqual(transpose([]), [])",
            "with self.assertRaises(ValueError): transpose([[1],[2,3]])")),
    lesson("gcd", "Напиши gcd(a, b) для целых чисел по алгоритму Евклида; результат неотрицательный, gcd(0,0) равен 0.",
           "Замена пары (a,b) на (b,a%b) сохраняет НОД. Абсолютные значения устраняют знак.",
           """def gcd(a, b):
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a""",
           ("self.assertEqual(gcd(54,24),6)", "self.assertEqual(gcd(-8,12),4)", "self.assertEqual(gcd(0,0),0)")),
    lesson("brackets", "Проверь баланс круглых скобок в строке функцией balanced(text); остальные символы игнорируй.",
           "Счётчик открытых скобок не должен становиться отрицательным, а после обхода должен быть нулём.",
           """def balanced(text):
    depth = 0
    for char in text:
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
            if depth < 0:
                return False
    return depth == 0""",
           ("self.assertTrue(balanced('(a(b)c)'))", "self.assertFalse(balanced(')('))", "self.assertFalse(balanced('((x)'))")),
    lesson("rotate", "Создай rotate_left(values, shift): поворот списка влево, включая отрицательные и большие сдвиги. Исходник не меняй.",
           "Нормализуем сдвиг по длине списка, затем соединяем два среза. Пустой список обрабатываем отдельно.",
           """def rotate_left(values, shift):
    if not values:
        return []
    k = shift % len(values)
    return values[k:] + values[:k]""",
           ("self.assertEqual(rotate_left([1,2,3],4),[2,3,1])", "self.assertEqual(rotate_left([1,2,3],-1),[3,1,2])",
            "self.assertEqual(rotate_left([],2),[])")),
    lesson("intersect", "Реализуй intersection_ordered(left, right): уникальные общие хешируемые элементы в порядке первого появления в left.",
           "Множество второго списка ускоряет проверку принадлежности, отдельное множество исключает повторы.",
           """def intersection_ordered(left, right):
    allowed = set(right)
    seen = set()
    result = []
    for value in left:
        if value in allowed and value not in seen:
            result.append(value)
            seen.add(value)
    return result""",
           ("self.assertEqual(intersection_ordered([3,1,3,2],[2,3]),[3,2])", "self.assertEqual(intersection_ordered([1],[2]),[])",
            "self.assertEqual(intersection_ordered([],[]),[])")),
    lesson("group", "Напиши group_lengths(words): сгруппируй строки по длине в словарь списков, сохрани порядок внутри групп.",
           "setdefault создаёт пустой список только для нового ключа, затем append добавляет слово.",
           """def group_lengths(words):
    result = {}
    for word in words:
        result.setdefault(len(word), []).append(word)
    return result""",
           ("self.assertEqual(group_lengths(['кот','я','дом']),{3:['кот','дом'],1:['я']})", "self.assertEqual(group_lengths([]),{})",
            "self.assertEqual(group_lengths(['']),{0:['']})")),
    lesson("stack", "Реализуй класс Stack с push(value), pop() и len(stack). pop пустого стека должен выдавать IndexError.",
           "Список хранит элементы в порядке поступления; pop удаляет последний. Каждый экземпляр получает отдельный список.",
           """class Stack:
    def __init__(self):
        self.items = []
    def push(self, value):
        self.items.append(value)
    def pop(self):
        return self.items.pop()
    def __len__(self):
        return len(self.items)""",
           ("s=Stack(); s.push(1); s.push(2); self.assertEqual(s.pop(),2); self.assertEqual(len(s),1)",
            "with self.assertRaises(IndexError): Stack().pop()", "a=Stack(); b=Stack(); a.push(3); self.assertEqual(len(b),0)")),
    lesson("moving-average", "Реализуй window_means(values, width): средние всех полных скользящих окон. width — строго положительное целое число.",
           "Первое окно суммируем один раз. Затем прибавляем новый элемент и вычитаем уходящий, получая линейную сложность.",
           """def window_means(values, width):
    if type(width) is not int or width <= 0:
        raise ValueError("invalid width")
    if len(values) < width:
        return []
    total = sum(values[:width])
    result = [total / width]
    for i in range(width, len(values)):
        total += values[i] - values[i-width]
        result.append(total / width)
    return result""",
           ("self.assertEqual(window_means([1,3,5,7],2),[2,4,6])", "self.assertEqual(window_means([1],2),[])",
            "with self.assertRaises(ValueError): window_means([1],0)")),
)

COURSE_ID = "python-foundations-v1"


def course_digest():
    value = [[item.id, item.task, item.answer, list(item.cases)] for item in LESSONS]
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def reference_tests(item):
    # Fixed assertions authored alongside the solution; not learner-provided code.
    body = ["import unittest", "from solution import *", "class ReferenceTests(unittest.TestCase):"]
    for i, case in enumerate(item.cases):
        body.extend([f"    def test_case_{i}(self):", "        " + case])
    return "\n".join(body) + "\n"


def verify_references(*, owner_approved=False):
    runner = PythonPracticeRunner()
    results = []
    for item in LESSONS:
        result = runner.run(item.code, reference_tests(item), owner_approved=owner_approved)
        results.append({"id": item.id, "passed": result.passed, "tests": result.tests_run})
    return {"course": COURSE_ID, "sha256": course_digest(), "lessons": len(results),
            "passed": sum(r["passed"] for r in results), "tests": sum(r["tests"] for r in results),
            "results": results, "weight_training_performed": False}


def stage_course(db_path, *, consent=False, expected_sha256):
    """Submit original course examples for review in existing DialogueCorpus only."""
    if consent is not True:
        raise PermissionError("Explicit course staging consent required")
    if expected_sha256 != course_digest():
        raise ValueError("Course checksum mismatch")
    corpus = DialogueCorpus(db_path)
    added = sum(corpus.submit(item.task, item.answer, source="curated", consent=True) for item in LESSONS)
    return {"course": COURSE_ID, "sha256": course_digest(), "added": added,
            "examples": [{"id": item.id, "digest": dialogue_digest(item.task, item.answer),
                          "source_ref": f"original:{COURSE_ID}:{item.id}",
                          "group_id": f"{COURSE_ID}:{item.id}"} for item in LESSONS],
            "automatically_authorized": False, "weight_training_performed": False}



def _read_holdout(path, expected_sha256):
    """Validate private holdout without evaluating or exporting answers."""
    file = Path(path)
    if file.is_symlink() or not file.is_file() or file.stat().st_size > 65536:
        raise ValueError("Invalid holdout file")
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Holdout checksum mismatch")
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise ValueError("Invalid holdout schema")
    cases = data.get("cases")
    if not isinstance(cases, list) or not 1 <= len(cases) <= 100:
        raise ValueError("Invalid holdout cases")
    def normal(text):
        return " ".join(normalize("NFKC", text).casefold().split())
    training = {normal(text) for item in LESSONS for text in (item.task, item.answer)}
    ids, prompts = set(), set()
    for case in cases:
        if (not isinstance(case, dict) or set(case) != {"id", "prompt", "expected"}
                or not isinstance(case["id"], str) or not isinstance(case["prompt"], str)
                or not 1 <= len(case["prompt"]) <= 2000 or not case["id"]
                or case["id"] in ids or normal(case["prompt"]) in prompts | training):
            raise ValueError("Duplicate or invalid holdout case")
        ids.add(case["id"])
        prompts.add(normal(case["prompt"]))
        json.dumps(case["expected"], allow_nan=False)
    return cases


def evaluate_holdout(ask, path, *, expected_sha256):
    """Score private output-prediction tasks; do not execute model-produced code."""
    if not callable(ask):
        raise TypeError("ask must be callable")
    cases = _read_holdout(path, expected_sha256)
    results = []
    for case in cases:
        try:
            answer = ask(case["prompt"] + "\nВерни только JSON-значение, без пояснений.")
            if not isinstance(answer, str) or len(answer) > 4000:
                raise ValueError("Invalid response")
            actual = json.loads(answer)
            passed = (json.dumps(actual, sort_keys=True, allow_nan=False) ==
                      json.dumps(case["expected"], sort_keys=True, allow_nan=False))
            error = None
        except Exception as exc:
            passed, error = False, type(exc).__name__
        results.append({"id": case["id"], "passed": passed, "error": error})
    return {"total": len(results), "passed": sum(r["passed"] for r in results),
            "holdout_sha256": expected_sha256, "results": results,
            "weight_training_performed": False}



def build_course_dataset(output_dir, *, expected_course_sha256, holdout_path,
                         expected_holdout_sha256, acquired_at, reviewed_by,
                         owner_approved=False, rights_confirmed=False, privacy_reviewed=False):
    """Build only the exact separately approved original teaching course.

    A fresh temporary DialogueCorpus is used, never a live memory database.
    The private holdout is checked for exact normalized overlap and never exported.
    The operator's attestations, not the software, establish training permission.
    """
    if not all(flag is True for flag in (owner_approved, rights_confirmed, privacy_reviewed)):
        raise PermissionError("Explicit course approval, rights and privacy review required")
    if expected_course_sha256 != course_digest():
        raise ValueError("Course checksum mismatch")
    holdout = _read_holdout(holdout_path, expected_holdout_sha256)
    target = Path(output_dir)
    if target.exists() or target.is_symlink():
        raise FileExistsError("Dataset must be a new directory")
    reference = verify_references(owner_approved=True)
    if reference["passed"] != reference["lessons"]:
        raise ValueError("Reference solution verification failed")
    with tempfile.TemporaryDirectory(prefix="jarvis-course-") as directory:
        root = Path(directory)
        db = root / "course.db"
        staged = stage_course(db, consent=True, expected_sha256=expected_course_sha256)
        corpus = DialogueCorpus(db)
        if staged["added"] != len(LESSONS):
            raise ValueError("Incomplete course staging")
        for item in staged["examples"]:
            if not corpus.review(item["digest"], approved=True):
                raise ValueError("Course review failed")
            corpus.authorize_training(item["digest"], license_id="LicenseRef-Owner-Training-Grant",
                source_ref=item["source_ref"], group_id=item["group_id"], acquired_at=acquired_at,
                reviewed_by=reviewed_by, rights_confirmed=True, privacy_reviewed=True)
        if len(corpus.training_rows()) != len(LESSONS):
            raise ValueError("Incomplete rights review")
        first, second = root / "first", root / "second"
        manifest = export_dataset(db, first)
        repeat = export_dataset(db, second)
        if manifest != repeat or any(p.read_bytes() != (second / p.name).read_bytes() for p in first.iterdir()):
            raise ValueError("Same-snapshot reproducibility check failed")
        target.mkdir()
        try:
            for file in first.iterdir():
                shutil.copyfile(file, target / file.name)
            verify_dataset(target, manifest["dataset_sha256"])
        except BaseException:
            shutil.rmtree(target)
            raise
    return {"course": COURSE_ID, "course_sha256": expected_course_sha256,
            "dataset": manifest, "reference_lessons_passed": reference["passed"],
            "reference_tests": reference["tests"], "holdout_cases": len(holdout),
            "holdout_sha256": expected_holdout_sha256, "holdout_exported": False,
            "same_snapshot_reproducible": True, "weight_training_performed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-reference", action="store_true")
    parser.add_argument("--stage-db")
    parser.add_argument("--course-sha256")
    parser.add_argument("--consent", action="store_true")
    args = parser.parse_args()
    if args.verify_reference:
        report = verify_references(owner_approved=args.consent)
        print(json.dumps(report, ensure_ascii=False))
        if report["passed"] != report["lessons"]:
            raise SystemExit(1)
    if args.stage_db:
        print(json.dumps(stage_course(args.stage_db, consent=args.consent,
                                      expected_sha256=args.course_sha256), ensure_ascii=False))
    if not args.verify_reference and not args.stage_db:
        parser.error("Choose reference verification or staging")


if __name__ == "__main__":
    main()
