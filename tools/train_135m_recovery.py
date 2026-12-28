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


def exam(text, label):
    correct, total = map(int, one(text, rf"^{label}_RESULT exact=(\d+) total=(\d+)$"))
    answers = re.findall(rf"^{label} question=(.*?) generated=.* expected=.* exact=(true|false) status=.*$", text, re.MULTILINE)
    scores = {q: ok == "true" for q, ok in answers}
    if total != 6 or len(answers) != total or len(scores) != total or sum(scores.values()) != correct:
        raise ValueError(f"Incomplete or inconsistent {label}")
    return correct, scores


def gate(text, start, updates, period, anchor=None):
    end = start + updates
    one(text, rf"^PASS resumed_checkpoint steps={end} parameters={PARAMETERS}$")
    replay, corpus, frames, targets, mass, inputs = map(int, one(
        text, r"^MASS_COUNTS replay_updates=(\d+) corpus_updates=(\d+) frames_touched=(\d+) supervised_targets=(\d+) corpus_targets=(\d+) input_tokens=(\d+)$"))
    if replay != updates - updates // period or corpus != updates // period or not (frames > 0 and 0 < mass <= targets <= inputs):
        raise ValueError("Training counters do not match policy")
    old_before, old_after = (metrics(text, f"VALIDATION_{x}") for x in ("BEFORE", "AFTER"))
    new_before, new_after = (metrics(text, f"CORPUS_VALIDATION_{x}") for x in ("BEFORE", "AFTER"))
    score_before, exam_before = exam(text, "EXAM_BEFORE")
    score_after, exam_after = exam(text, "EXAM")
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
    return {"passed": not reasons, "reasons": reasons, "anchor": anchor, "old_before": old_before, "old_after": old_after,
            "corpus_before": new_before, "corpus_after": new_after, "exam_before": score_before,
            "exam_after": score_after, "replay_updates": replay, "corpus_updates": corpus,
            "replay_targets": targets - mass, "corpus_targets": mass}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_checksums(directory, filenames, name="SHA256SUMS"):
    (directory / name).write_text("".join(f"{digest(directory / filename)}  {filename}\n" for filename in filenames))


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
    with open(output, "a") as out:
        out.write(f"step={step}\nrun={run}\nartifact={name}\n")
    print(f"RESOLVED_PARENT step={step} run={run} artifact={name}")


def recover(start, updates, attempt_fn, diagnostics, anchor=None):
    """The callback must load the same original parent for every attempt."""
    diagnostics.mkdir()
    if updates != 16:
        raise ValueError("Invalid adaptive round budget")
    for attempt, (size, period, scale) in enumerate(POLICIES, 1):
        print(f"RECOVERY_ATTEMPT {attempt}/{len(POLICIES)} updates={size} period={period} scale={scale}", flush=True)
        output, log = attempt_fn(attempt, size, period, scale)
        info = gate(log, start, size, period, anchor)
        info.update(attempt=attempt, updates=size, end_step=start+size, replay_period=period, lr_scale=scale)
        (diagnostics / f"attempt-{attempt}.json").write_text(json.dumps(info, indent=2) + "\n")
        print("RETENTION", json.dumps(info), flush=True)
        if info["passed"]:
            return output, info
        shutil.rmtree(output)
    raise RuntimeError("Retention rejected all bounded attempts; last accepted parent retained")


def train(start, updates, parent_run, parent_artifact):
    if updates != 16 or start < 336 or parent_artifact != f"jarvis-135m-mass-candidate-{start}":
        raise ValueError("Invalid training round")
    parent = Path("previous")
    if Path("result").exists() or Path("diagnostics").exists():
        raise ValueError("Refusing to overwrite an existing round")
    diagnostics = Path("diagnostics")
    frame_names = ("train.jrvdlg", "validation.jrvdlg")

    def attempt_fn(attempt, size, period, scale):
        subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=parent, check=True)
        candidate = Path(f"attempt-{attempt}")
        candidate.mkdir()
        log_path = diagnostics / f"attempt-{attempt}.log"
        env = dict(os.environ, JARVIS_REPLAY_PERIOD=str(period), JARVIS_LR_SCALE=str(scale))
        command = ["native-reference/target/release/jarvis-dialogue-mass", str(parent / "vocab.jrvbpe"),
                   "native-reference/corpora/dialogue-ru-v2/train.tsv", "native-reference/corpora/dialogue-ru-v2/validation.tsv",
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

    anchor = None
    if start > 336:
        parent_report = json.loads((parent / "retention.json").read_text())
        if parent_report["passed"] is not True:
            raise ValueError("Parent retention report not accepted")
        anchor = parent_report["anchor"]
    candidate, info = recover(start, updates, attempt_fn, diagnostics, anchor)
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
