"""Versioned, checkpoint-bound knowledge ledger and deterministic replay curriculum.

Exam questions are never copied into replay. The ledger records demonstrated
skills, not an assertion that the model has learned the entire subject.
"""
from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
import re
import unicodedata

EXAM_TOTAL = 12
LEGACY_TOTAL = 6
MINIMUM_ACCEPTED_STEP = 400
SCHEMA = 1


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(question):
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def read_tsv(data):
    rows = []
    seen = set()
    for line in data.decode("utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 2 or not all(f.strip() for f in fields):
            raise ValueError("Invalid curriculum TSV")
        q, a = fields
        key = normalized(q)
        if key in seen:
            raise ValueError("Duplicate curriculum question")
        seen.add(key)
        rows.append((q, a))
    if not rows:
        raise ValueError("Empty curriculum")
    return rows


def curriculum(train_data, exam_data):
    train = read_tsv(train_data)
    exam = read_tsv(exam_data)
    if len(exam) != EXAM_TOTAL:
        raise ValueError("Unexpected exam size")
    if {normalized(q) for q, _ in train} & {normalized(q) for q, _ in exam}:
        raise ValueError("Exam prompt leaked into training")
    groups = defaultdict(deque)
    for row in train:
        groups[row[1]].append(row)
    if len(groups) != 12 or len(train) != 84 or any(len(g) != 7 for g in groups.values()):
        raise ValueError("Unexpected replay curriculum shape; version migration required")
    if set(groups) != {a for _, a in exam}:
        raise ValueError("Replay and exam skills differ")
    # Deterministic cycles over skills, not adjacent examples of one answer.
    ordered = []
    while any(groups.values()):
        for answer in sorted(groups):
            if groups[answer]:
                ordered.append(groups[answer].popleft())
    replay = "".join(f"{q}\t{a}\n" for q, a in ordered).encode("utf-8")
    return dict(exam), replay


# Rust debug strings for these fixed, printable TSV questions and answers
# are JSON compatible. Generated text can contain Rust-specific escapes;
# capture it without interpreting or evaluating it.
_QUOTED = r'"(?:[^"\\]|\\.)*"'
def parse_exam(text, label, total, suite=None):
    results = re.findall(rf"^{label}_RESULT exact=(\d+) total=(\d+)$", text, re.MULTILINE)
    if len(results) != 1:
        raise ValueError(f"Missing or duplicated {label} result")
    correct, reported = map(int, results[0])
    rows = re.findall(
        rf"^{label} question=({_QUOTED}) generated={_QUOTED} expected=({_QUOTED}) exact=(true|false) status=(.*)$",
        text, re.MULTILINE)
    scores, expected = {}, {}
    for q, a, ok, status in rows:
        q, a = json.loads(q), json.loads(a)
        if q in scores or (ok == "true" and not status.startswith("Ok(")):
            raise ValueError(f"Invalid {label} answer record")
        scores[q] = ok == "true"
        expected[q] = a
    if reported != total or len(rows) != total or len(scores) != total or sum(scores.values()) != correct:
        raise ValueError(f"Incomplete or inconsistent {label}")
    if suite is not None and list(expected.items()) != list(suite.items())[:total]:
        raise ValueError(f"{label} suite mismatch")
    return correct, scores, expected


@dataclass(frozen=True)
class Baseline:
    suite: dict
    suite_sha: str
    replay: bytes
    replay_sha: str
    mastered: dict
    cursor: int
    start: int

    def advance(self, text, before, after, end, replay_updates):
        matches = re.findall(r"^REPLAY_CURSOR start=(\d+) end=(\d+) windows=(\d+)$", text, re.MULTILINE)
        if len(matches) != 1 or tuple(map(int, matches[0])) != (
                self.cursor, self.cursor + replay_updates, 84):
            raise ValueError("Replay cursor mismatch")
        if not all(before.get(q) is True for q in self.mastered):
            raise ValueError("Accepted parent failed to reproduce a recorded skill")
        mastered = dict(self.mastered)
        for q, ok in before.items():
            if ok and q not in mastered:
                mastered[q] = {"expected": self.suite[q], "first_verified_step": self.start}
        lost = sorted(q for q in mastered if not after.get(q, False))
        for q, ok in after.items():
            if ok and q not in mastered:
                mastered[q] = {"expected": self.suite[q], "first_verified_step": end}
        return {
            "schema": SCHEMA, "suite_sha256": self.suite_sha,
            "replay_sha256": self.replay_sha, "exam_total": EXAM_TOTAL,
            "replay_cursor": self.cursor + replay_updates,
            "mastered": mastered, "lost_skills": lost,
        }


def load_baseline(start, report, parent_log, train_data, exam_data):
    if start < MINIMUM_ACCEPTED_STEP or report.get("passed") is not True:
        raise ValueError("Refusing pre-400 or unaccepted checkpoint")
    suite, replay = curriculum(train_data, exam_data)
    suite_sha, replay_sha = sha(exam_data), sha(replay)
    if "continual" not in report:
        # Legacy checkpoints already carried a verified six-question exam.
        # Start a new independent replay cursor without altering model weights.
        count, scores, _ = parse_exam(parent_log, "EXAM", LEGACY_TOTAL, suite)
        if report.get("exam_after") != count:
            raise ValueError("Legacy checkpoint exam mismatch")
        mastered = {q: {"expected": suite[q], "first_verified_step": start}
                    for q, ok in scores.items() if ok}
        cursor = 0
    else:
        state = report["continual"]
        if (state["schema"] != SCHEMA or state["suite_sha256"] != suite_sha
                or state["replay_sha256"] != replay_sha
                or state["exam_total"] != EXAM_TOTAL or state["lost_skills"] != []):
            raise ValueError("Retention schema/curriculum changed; explicit migration required")
        count, scores, _ = parse_exam(parent_log, "EXAM", EXAM_TOTAL, suite)
        mastered, cursor = state["mastered"], state["replay_cursor"]
        if (report.get("exam_after") != count or type(cursor) is not int
                or not 0 <= cursor <= start or set(mastered) != {q for q, ok in scores.items() if ok}):
            raise ValueError("Invalid accepted knowledge ledger")
        for q, entry in mastered.items():
            if (entry["expected"] != suite[q] or type(entry["first_verified_step"]) is not int
                    or not MINIMUM_ACCEPTED_STEP <= entry["first_verified_step"] <= start):
                raise ValueError("Invalid checkpoint skill evidence")
    return Baseline(suite, suite_sha, replay, replay_sha, mastered, cursor, start)
