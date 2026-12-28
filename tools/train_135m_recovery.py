"""Bounded recovery controller for the existing native 135M stream.

A failed quality gate never becomes a parent. Technical failures fail closed.
The trainer always reloads the same verified checkpoint/cursor on a retry.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess

from continual_retention import EXAM_TOTAL, MINIMUM_ACCEPTED_STEP, load_baseline, parse_exam

BROAD = ((40, 20, 0.015625), (20, 20, 0.00390625), (20, 20, 0.0009765625))
POLICIES = ((16, 4, 0.125), (8, 4, 0.0625), (4, 4, 0.03125), (4, 2, 0.015625))
PARAMETERS = 135285504


def one(text, pattern):
    hits = re.findall(pattern, text, re.MULTILINE)
    if len(hits) != 1:
        raise ValueError(f"Expected exactly one log record: {pattern}")
    return hits[0]


def metrics(text, label):
    loss, accuracy, tokens = one(text, rf"^{label} loss=(\S+) accuracy=(\S+) tokens=(\d+)(?: windows=\d+)?$")
    loss, accuracy, tokens = float(loss), float(accuracy), int(tokens)
    if not (math.isfinite(loss) and loss >= 0 and math.isfinite(accuracy) and 0 <= accuracy <= 1 and tokens > 0):
        raise ValueError(f"Invalid {label}")
    return loss, accuracy, tokens



def gate(text, start, updates, period, anchor=None, baseline=None):
    end = start + updates
    one(text, rf"^PASS resumed_checkpoint steps={end} parameters={PARAMETERS}$")
    replay, corpus, frames, targets, mass, inputs = map(int, one(
        text, r"^MASS_COUNTS replay_updates=(\d+) corpus_updates=(\d+) frames_touched=(\d+) supervised_targets=(\d+) corpus_targets=(\d+) input_tokens=(\d+)$"))
    history = {}
    if period == 20:
        count, tokens, offset, index, completed = map(int, one(
            text, r"^HISTORY updates=(\d+) targets=(\d+) cursor=(\d+):(\d+) completed_frames=(\d+)$"))
        if (updates % 20 or count != updates // 4 or replay != updates // 20
                or corpus != updates * 14 // 20 or offset < 9 or not 0 < tokens < targets - mass
                or not 0 <= completed <= frames <= corpus or frames - completed > 1):
            raise ValueError("Invalid history accounting")
        history = dict(history_cursor=f"{offset}:{index}", history_updates=count,
                       history_targets=tokens, completed_frames=completed)
    elif replay != updates - updates // period or corpus != updates // period:
        raise ValueError("Training counters do not match policy")
    if not (frames > 0 and 0 < mass <= targets <= inputs):
        raise ValueError("Training counters do not match policy")
    old_before, old_after = (metrics(text, f"VALIDATION_{x}") for x in ("BEFORE", "AFTER"))
    new_before, new_after = (metrics(text, f"CORPUS_VALIDATION_{x}") for x in ("BEFORE", "AFTER"))
    total = EXAM_TOTAL if baseline is not None else 6
    suite = baseline.suite if baseline is not None else None
    score_before, exam_before, expected_before = parse_exam(text, "EXAM_BEFORE", total, suite)
    score_after, exam_after, expected_after = parse_exam(text, "EXAM", total, suite)
    if expected_before != expected_after:
        raise ValueError("Exam targets changed")
    if old_before[2] != old_after[2] or new_before[2] != new_after[2] or exam_before.keys() != exam_after.keys():
        raise ValueError("Validation/test set changed")
    if anchor is None:
        anchor = {"old": old_before, "corpus": new_before}
    reasons = []
    for name, after in (("old", old_after), ("corpus", new_after)):
        initial = anchor[name]
        if len(initial) != 3 or initial[2] != after[2] or not all(math.isfinite(x) for x in initial):
            raise ValueError("Invalid chain anchor")
        if after[0] > initial[0] * 1.05:
            reasons.append(f"{name} loss exceeded original chain baseline by 5%")
        if after[1] < initial[1]:
            reasons.append(f"{name} accuracy below original chain baseline")
    for name, before, after in (("old", old_before, old_after), ("corpus", new_before, new_after)):
        if after[0] > before[0] * 1.05:
            reasons.append(f"{name} loss increased over 5%")
        if after[1] < before[1]:
            reasons.append(f"{name} token accuracy decreased")
    if any(ok and not exam_after[q] for q, ok in exam_before.items()):
        reasons.append("previously correct exam answer lost")
    info = {"passed": not reasons, "reasons": reasons, "anchor": anchor, "old_before": old_before, "old_after": old_after,
            "corpus_before": new_before, "corpus_after": new_after, "exam_before": score_before,
            "exam_after": score_after, "exam_total": total, "replay_updates": replay, "corpus_updates": corpus,
            "replay_targets": targets - mass - history.get("history_targets", 0), "corpus_targets": mass,
            "input_tokens": inputs, "supervised_targets": targets, **history}
    if baseline is not None:
        if baseline.start != start:
            raise ValueError("Ledger belongs to another checkpoint")
        state = baseline.advance(text, exam_before, exam_after, end, replay)
        if state["lost_skills"]:
            # The previous-answer gate already rejects a loss. Keep named evidence.
            if info["passed"]:
                raise ValueError("Knowledge ledger disagrees with gate")
        info["continual"] = state
    return info


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_checksums(directory, filenames, name="SHA256SUMS"):
    (directory / name).write_text("".join(f"{digest(directory / filename)}  {filename}\n" for filename in filenames))


def verify_parent(parent, start):
    required = {"trainer.jrvt", "vocab.jrvbpe", "cursor.txt", "retention.json", "retention.txt",
                "training.txt", "manifest.txt", "FRAME_SHA256SUMS", "DATASET_SHA256SUMS",
                "dataset-manifest.json"}
    names = []
    for line in (parent / "SHA256SUMS").read_text().splitlines():
        match = re.fullmatch(r"[a-f0-9]{64} [ *]([A-Za-z0-9_.-]+)", line)
        if not match:
            raise ValueError("Invalid parent checksum entry")
        names.append(match[1])
    if set(names) != required or len(names) != len(required):
        raise ValueError("Parent evidence is not completely checksum-protected")
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=parent, check=True)
    if ((parent / "retention.txt").read_text().strip() != "retention=PASS"
            or (parent / "cursor.txt").read_text().split()[0] != str(start)
            or f"steps={start}" not in (parent / "manifest.txt").read_text().splitlines()):
        raise ValueError("Parent checkpoint metadata mismatch")


def choose_parent(entries, seed_run=52189369965, seed_step=336):
    """Select the greatest accepted step with a matching unexpired candidate.

    Keep marker metadata longer than the heavy artifact: never silently resume
    from an older checkpoint if the latest marker's weights are unavailable.
    """
    accept = []
    for run, artifacts in entries:
        for a in artifacts:
            m = re.fullmatch(r"jarvis-135m-accepted-(\d+)", a["name"])
            if m:
                step = int(m[1])
                name = f"jarvis-135m-mass-candidate-{step}"
                weights = [x for x in artifacts if x["name"] == name and not x["expired"]]
                if step <= seed_step:
                    raise ValueError("Unexpected accepted marker at/below seed")
                accept.append((step, run, name, bool(weights) and not a["expired"]))
    if not accept:
        return seed_step, seed_run, f"jarvis-135m-mass-candidate-{seed_step}"
    step, run, name, available = max(accept)
    if not available:
        raise RuntimeError(f"Accepted step {step} needs archive restore; refusing rollback")
    return step, run, name


def resolve(repo, current_run, output):
    def pages(endpoint):
        return json.loads(subprocess.check_output(["gh", "api", "--paginate", "--slurp", endpoint], text=True))
    runs = [r for page in pages(f"repos/{repo}/actions/workflows/470890584/runs?branch=feature%2Fnative-model-init&per_page=100")
            for r in page["workflow_runs"] if r["id"] != current_run and r["status"] == "completed"]
    entries = []
    for run in runs:
        artifacts = [a for page in pages(f"repos/{repo}/actions/runs/{run['id']}/artifacts?per_page=100") for a in page["artifacts"]]
        entries.append((run["id"], artifacts))
    step, run, name = choose_parent(entries)
    if step < MINIMUM_ACCEPTED_STEP:
        raise RuntimeError("Known accepted checkpoint 400 or newer is unavailable; restore archive instead of resetting")
    with open(output, "a") as out:
        out.write(f"step={step}\nrun={run}\nartifact={name}\n")
    print(f"RESOLVED_PARENT step={step} run={run} artifact={name}")


def recover(start, updates, attempt_fn, diagnostics, anchor=None, baseline=None):
    """The callback must load the same original parent for every attempt."""
    diagnostics.mkdir()
    if updates not in (16, 40):
        raise ValueError("Invalid adaptive round budget")
    policies = BROAD if updates == 40 else POLICIES
    for attempt, (size, period, scale) in enumerate(policies, 1):
        print(f"RECOVERY_ATTEMPT {attempt}/{len(policies)} updates={size} period={period} scale={scale}", flush=True)
        output, log = attempt_fn(attempt, size, period, scale)
        info = gate(log, start, size, period, anchor, baseline)
        info.update(attempt=attempt, updates=size, end_step=start+size, replay_period=period, lr_scale=scale)
        (diagnostics / f"attempt-{attempt}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
        print("RETENTION", json.dumps(info, ensure_ascii=False), flush=True)
        if info["passed"]:
            return output, info
        shutil.rmtree(output)
    raise RuntimeError("Retention rejected all bounded attempts; last accepted parent retained")


def train(start, updates, parent_run, parent_artifact):
    if updates not in (16, 40) or start < MINIMUM_ACCEPTED_STEP or parent_artifact != f"jarvis-135m-mass-candidate-{start}":
        raise ValueError("Invalid training round")
    parent = Path("previous")
    if Path("result").exists() or Path("diagnostics").exists():
        raise ValueError("Refusing to overwrite an existing round")
    diagnostics = Path("diagnostics")
    frame_names = ("train.jrvdlg", "validation.jrvdlg")
    # Verify again here before trusting the old retention report and lesson cursor.
    verify_parent(parent, start)
    corpus = Path("native-reference/corpora/dialogue-ru-v2")
    validation = corpus / "validation.tsv"
    parent_report = json.loads((parent / "retention.json").read_text())
    baseline = load_baseline(start, parent_report,
                             (parent / "training.txt").read_text(),
                             (corpus / "train.tsv").read_bytes(), validation.read_bytes())
    replay_path = Path("replay-curriculum.tsv")
    with replay_path.open("xb") as stream:
        stream.write(baseline.replay)
    print(f"CONTINUAL_BASELINE step={start} mastered={len(baseline.mastered)} exam_total={EXAM_TOTAL} replay_cursor={baseline.cursor}", flush=True)

    history = parent_report.get("history_cursor", "9:0")
    if parent_report.get("replay_period") == 20 and "history_cursor" not in parent_report:
        raise ValueError("Missing accepted history cursor")

    def attempt_fn(attempt, size, period, scale):
        subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=parent, check=True)
        candidate = Path(f"attempt-{attempt}")
        candidate.mkdir()
        log_path = diagnostics / f"attempt-{attempt}.log"
        env = dict(os.environ, JARVIS_HISTORY=history, JARVIS_REPLAY_PERIOD=str(period), JARVIS_LR_SCALE=str(scale),
                   JARVIS_EXAM_LIMIT=str(EXAM_TOTAL), JARVIS_REPLAY_CURSOR=str(baseline.cursor))
        command = ["native-reference/target/release/jarvis-dialogue-mass", str(parent / "vocab.jrvbpe"),
                   str(replay_path), str(validation),
                   *frame_names, str(size), str(parent / "trainer.jrvt"), str(candidate),
                   str(parent / "cursor.txt"), "creator-authorized-experimental-training"]
        with log_path.open("w") as log:
            process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if process.wait():
                raise RuntimeError(f"Trainer technical failure: attempt {attempt}")
        if (candidate / "cursor.txt").read_text().split()[0] != str(start + size) or not (candidate / "trainer.jrvt").stat().st_size:
            raise ValueError("Invalid produced checkpoint")
        return candidate, log_path.read_text()

    anchor = parent_report["anchor"]
    candidate, info = recover(start, updates, attempt_fn, diagnostics, anchor, baseline)
    # Only a successfully validated candidate receives the canonical name.
    result = Path("result")
    candidate.rename(result)
    shutil.copyfile(parent / "vocab.jrvbpe", result / "vocab.jrvbpe")
    shutil.copyfile("normalized/manifest.json", result / "dataset-manifest.json")
    (result / "FRAME_SHA256SUMS").write_text("".join(f"{digest(Path(n))}  {n}\n" for n in frame_names))
    write_checksums(result, ["dataset-manifest.json"], "DATASET_SHA256SUMS")
    (result / "retention.txt").write_text("retention=PASS\n")
    shutil.copyfile(diagnostics / f"attempt-{info['attempt']}.log", result / "training.txt")
    shutil.copyfile(diagnostics / f"attempt-{info['attempt']}.json", result / "retention.json")
    (result / "manifest.txt").write_text(
        f"state=experimental_candidate\nrun_id={os.environ['GITHUB_RUN_ID']}\nparent_run={parent_run}\n"
        f"parent_artifact={parent_artifact}\ncorpus_run=52174443424\nsteps={info['end_step']}\n"
        f"accepted_updates={info['updates']}\n"
        f"continual_schema=1\nexam_total={info['exam_total']}\n"
        f"mastered_skills={len(info['continual']['mastered'])}\n"
        f"replay_cursor={info['continual']['replay_cursor']}\n"
        f"replay_period={info['replay_period']}\nlr_scale={info['lr_scale']}\n"
        f"external_staging_weights_trained=true\ncode_sha={os.environ['GITHUB_SHA']}\n")
    write_checksums(result, ["trainer.jrvt", "vocab.jrvbpe", "cursor.txt", "dataset-manifest.json",
                             "FRAME_SHA256SUMS", "DATASET_SHA256SUMS", "manifest.txt", "retention.txt",
                             "training.txt", "retention.json"])
    print(f"ACCEPTED step={info['end_step']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("resolve")
    p.add_argument("--repo", required=True)
    p.add_argument("--current-run", type=int, required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("train")
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--parent-run", type=int, required=True)
    p.add_argument("--parent-artifact", required=True)
    args = parser.parse_args()
    if args.command == "resolve":
        resolve(args.repo, args.current_run, args.output)
    else:
        train(args.start, args.updates, args.parent_run, args.parent_artifact)
