"""Verified 135M three-pass runner. Only used on the user's GPU VM."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid

import requests
from prepare_1b_gpu_probe import CORPUS, LIMITS, check_corpus, download, extract_file, sha256

PARTS = [["https://api.github.com/repos/Sheff1981/jarvis-models/releases/assets/965728646",1073741824,"9ca51eedcef1ebcf078a88f35d9276b1438d0a3166cfafdd97b6bb8412c03ae9"],["https://api.github.com/repos/Sheff1981/jarvis-models/releases/assets/965728642",1073741824,"b210ef294227bb1e8a0f05375b46b03e2d48b6c549a0903e13e27564e42ebb5f"],["https://api.github.com/repos/Sheff1981/jarvis-models/releases/assets/965728726",147404388,"616cec07b471fad00384793273ccacd7db0b144565ede716529d70c1f5e9ea76"]]
SOURCE_ZIP_SHA = "7b28fd60d6b95258e424a162a2e5de0abaa6bf8b6b5087ed0005705f9f3c0a0d"
MODELS = "https://api.github.com/repos/Sheff1981/jarvis-models"
PREFIX = "135m-epochs3-cuda-step-"
LIMITS["trainer.jrvt"] = 3 * 1024**3

def prepare(output, token):
    if output.exists():
        check_corpus(output)
        if not (output / "trainer.jrvt").is_file() or not (output / "vocab.jrvbpe").is_file():
            raise ValueError("Incomplete input directory")
        # Bind reused native inputs to the verified migration before using them.
        record = json.loads((output / "verified-inputs.json").read_text())
        if record["source_zip_sha"] != SOURCE_ZIP_SHA:
            raise ValueError("Wrong source archive")
        for name in ("trainer.jrvt", "vocab.jrvbpe"):
            if sha256(output / name) != record[name]:
                raise ValueError("Native input digest mismatch")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < 12 * 1024**3:
        raise RuntimeError("Need at least 12 GiB free disk")
    with tempfile.TemporaryDirectory(prefix="135m-inputs-", dir=output.parent) as temp:
        t = Path(temp)
        staged = t / "inputs"
        staged.mkdir()
        source = t / "source.zip"
        with source.open("xb") as f:
            for a in PARTS:
                download(a, f, token)
        if sha256(source) != SOURCE_ZIP_SHA:
            raise ValueError("Source archive SHA mismatch")
        for name in ("trainer.jrvt", "vocab.jrvbpe"):
            extract_file(source, name, staged / name)
        record = {"source_zip_sha": SOURCE_ZIP_SHA}
        for name in ("trainer.jrvt", "vocab.jrvbpe"):
            record[name] = sha256(staged / name)
        (staged / "verified-inputs.json").write_text(json.dumps(record))
        source.unlink()
        corpus = t / "corpus.zip"
        with corpus.open("xb") as f:
            download(CORPUS, f, token)
        for name in ("manifest.json", "train.jrvtext", "validation.jrvtext"):
            extract_file(corpus, name, staged / name)
        check_corpus(staged)
        staged.rename(output)

def auth(token):
    return {"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json"}

def request(method, url, token, **kw):
    try:
        with requests.request(method, url, headers=auth(token), timeout=(30, 180), **kw) as r:
            if not r.ok:
                raise RuntimeError(f"GitHub API {method} returned HTTP {r.status_code}")
            return r.json()
    except requests.RequestException:
        raise RuntimeError(f"GitHub API {method} failed") from None

def releases(token):
    all_releases = []
    for page in range(1, 101):
        batch = request("GET", MODELS + "/releases", token, params={"per_page": 100, "page": page})
        all_releases.extend(batch)
        if len(batch) < 100:
            return all_releases
    raise RuntimeError("Release pagination limit; refusing ambiguous resume")

def find_latest(token):
    candidates = []
    for release in releases(token):
        tag = release.get("tag_name", "")
        if not release.get("draft") or not tag.startswith(PREFIX):
            continue
        assets = {x["name"]: x for x in release["assets"] if x.get("state") == "uploaded"
                  and (x.get("digest") or "").startswith("sha256:")}
        if set(assets) != {"state.safetensors", "manifest.json"}:
            continue
        try:
            step = int(tag[len(PREFIX):].split("-", 1)[0])
        except ValueError:
            continue
        candidates.append((step, release["id"], assets))
    return max(candidates, key=lambda a: (a[0], a[1])) if candidates else None

def restore_latest(root, token):
    found = find_latest(token)
    if found is None:
        return None
    step, _, assets = found
    dest = root / f"remote-step-{step}"
    if dest.exists():
        raise FileExistsError("Remote restore destination exists")
    with tempfile.TemporaryDirectory(prefix="restore-", dir=root) as temp:
        staged = Path(temp) / "checkpoint"
        staged.mkdir()
        for name in ("manifest.json", "state.safetensors"):
            a = assets[name]
            with (staged / name).open("xb") as f:
                download([a["url"], a["size"], a["digest"][7:]], f, token)
        m = json.loads((staged / "manifest.json").read_text())
        if m["cursor"]["step"] != step or sha256(staged / "state.safetensors") != m["weights_sha"]:
            raise ValueError("Remote checkpoint mismatch")
        staged.rename(dest)
    print(f"PASS restored remote step={step}", flush=True)
    return dest

def archive(checkpoint, token):
    m = json.loads((checkpoint / "manifest.json").read_text())
    step = m["cursor"]["step"]
    state = checkpoint / "state.safetensors"
    if sha256(state) != m["weights_sha"]:
        raise ValueError("Local checkpoint digest mismatch")
    tag = f"{PREFIX}{step}-{uuid.uuid4().hex[:8]}"
    release = request("POST", MODELS + "/releases", token,
                      json={"tag_name": tag, "name": f"JARVIS 135M GPU epochs step {step}",
                            "body": "Experimental, not accepted; FP32 AdamW moments. Resume only with manifest and verified SHA256.",
                            "draft": True})
    if not release.get("draft"):
        raise RuntimeError("Refusing non-draft publication")
    for name in ("state.safetensors", "manifest.json"):
        path = checkpoint / name
        before = sha256(path)
        with path.open("rb") as file:
            try:
                with requests.post(f"https://uploads.github.com/repos/Sheff1981/jarvis-models/releases/{release['id']}/assets",
                                   params={"name": name}, headers={**auth(token), "Content-Type": "application/octet-stream"},
                                   data=file, timeout=(30, 900)) as response:
                    if not response.ok:
                        raise RuntimeError(f"Upload returned HTTP {response.status_code}")
                    asset = response.json()
            except requests.RequestException:
                raise RuntimeError("Archive upload failed; keep local checkpoint") from None
        if asset["size"] != path.stat().st_size or asset.get("digest") != "sha256:" + before:
            raise ValueError("Remote archive digest mismatch")
        print(f"PASS draft release asset {name} sha256={before}", flush=True)
    print(f"ARCHIVED step={step} release={release['id']} draft=true", flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 8:
        parser.error("rounds must be 1..8 per session")
    token = os.environ.get("JARVIS_GITHUB_TOKEN")
    if not token:
        parser.error("Use remote secret JARVIS_GITHUB_TOKEN with private archive access and Contents write on jarvis-models")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    # Check permissions before training, not after hours of compute.
    if not request("GET", MODELS, token).get("permissions", {}).get("push", False):
        raise RuntimeError("GitHub token must have archive write permission; no training started")
    inputs = work / "inputs"
    prepare(inputs, token)
    run_dir = work / ("run-" + uuid.uuid4().hex[:8])
    run_dir.mkdir()
    parent = restore_latest(run_dir, token) or inputs / "trainer.jrvt"
    binary = Path("native-accelerator/target/release/jarvis-native-accelerator").resolve()
    if not binary.is_file():
        raise FileNotFoundError("Compile the Rust accelerator first")
    env = os.environ.copy()
    env.pop("JARVIS_GITHUB_TOKEN", None)
    for _ in range(args.rounds):
        if parent.is_dir():
            m = json.loads((parent / "manifest.json").read_text())
            if m["cursor"]["epoch"] == 3:
                print("PASS all three complete corpus passes"); return
        out = run_dir / ("round-" + uuid.uuid4().hex[:8])
        subprocess.run([str(binary), "epochs-135m", str(inputs), str(parent), str(out), "250"],
                       env=env, check=True)
        checkpoints = sorted(out.glob("step-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not checkpoints:
            raise RuntimeError("No completed checkpoint; nothing archived")
        for checkpoint in checkpoints:
            archive(checkpoint, token)
        parent = checkpoints[-1]
    print("Round budget complete. Run again to resume the last verified draft checkpoint.", flush=True)

if __name__ == "__main__":
    main()
