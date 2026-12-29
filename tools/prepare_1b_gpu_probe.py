"""Prepare pinned JARVIS GPU probe inputs on the remote VM, never on the phone."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

PARTS = [["https://api.github.com/repos/Sheff1981/jarvis-models/releases/assets/962592111",1073741824,"b7d673b2b6892a0b896908562f7e3378c38a8b8c3cd6a48792b307777a8e36c8"],["https://api.github.com/repos/Sheff1981/jarvis-models/releases/assets/962592121",1073741824,"254abcd55c7385f0ef52bd93050697ec1219cd4273e905a6cc28ab890e68dfa8"],["https://api.github.com/repos/Sheff1981/jarvis-models/releases/assets/962592185",108763782,"aaf7ea3ba0e07becbbb39ba2e0d571d5c793045507f9afb36f0951795f4b38cb"]]
CORPUS = ["https://api.github.com/repos/Sheff1981/jarvis-data/releases/assets/958286791",422519828,"ca784a99fa93da8e92331778011ec0bb064b59b10d534e04eaf3fa1cdffb344e"]
MODEL_ZIP_SHA = "d9947cc4ff5dca2f4f3a014a4ea3ef76ad4e87a3a55e8b66548962a49b8938bb"
BLOCK = 1024 * 1024
LIMITS = {"vocab.jrvbpe": 16 * BLOCK, "manifest.json": BLOCK,
          "train.jrvtext": 4 * 1024 * BLOCK, "validation.jrvtext": 512 * BLOCK}

def download(asset, dest, token):
    import requests
    url, expected_size, expected_hash = asset
    if not url.startswith("https://api.github.com/repos/Sheff1981/"):
        raise ValueError("Unexpected GitHub asset URL")
    sha = hashlib.sha256()
    count = 0
    try:
        # requests removes Authorization on cross-host redirects.
        with requests.get(url, headers={"Authorization": "Bearer " + token,
                                       "Accept": "application/octet-stream"},
                          stream=True, timeout=(30, 120)) as response:
            if response.status_code != 200:
                raise RuntimeError(f"GitHub asset download returned HTTP {response.status_code}")
            for data in response.iter_content(BLOCK):
                if not data:
                    continue
                count += len(data)
                if count > expected_size:
                    raise ValueError("Unexpected asset size")
                sha.update(data)
                dest.write(data)
    except requests.RequestException:
        raise RuntimeError("GitHub asset network request failed") from None
    if count != expected_size or sha.hexdigest() != expected_hash:
        raise ValueError("GitHub asset SHA256 or byte count mismatch")
    print(f"PASS asset {url.rsplit('/',1)[1]} bytes={count} sha256={expected_hash}", flush=True)

def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def extract_file(archive, name, dest):
    # Never extract arbitrary paths, links or other archive contents.
    with zipfile.ZipFile(archive) as z:
        matches = [x for x in z.infolist() if not x.is_dir() and x.filename.rsplit("/", 1)[-1] == name]
        if len(matches) != 1 or not 0 < matches[0].file_size <= LIMITS[name]:
            raise ValueError(f"Missing, duplicate or oversized member: {name}")
        count = 0
        with z.open(matches[0]) as source, dest.open("xb") as out:
            while chunk := source.read(BLOCK):
                count += len(chunk)
                if count > LIMITS[name]:
                    raise ValueError("Member size exceeds budget")
                out.write(chunk)
        if count != matches[0].file_size:
            raise ValueError("Member byte count mismatch")

def check_corpus(root):
    manifest = json.loads((root / "manifest.json").read_text())
    for split in ("train", "validation"):
        path = root / (split + ".jrvtext")
        if sha256(path) != manifest["splits"][split]["sha256"]:
            raise ValueError(f"{split} manifest digest mismatch")
        with path.open("rb") as f:
            if f.read(8) != b"JRVTEXT1":
                raise ValueError("Wrong corpus framing")

def prepare(output, token):
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Output exists; choose a fresh path")
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < 8 * 1024**3:
        raise RuntimeError("At least 8 GiB free disk required")
    with tempfile.TemporaryDirectory(prefix="jarvis-1b-", dir=output.parent) as temp:
        root = Path(temp)
        staged = root / "inputs"
        staged.mkdir()
        model_zip = root / "vocab-source.zip"
        with model_zip.open("xb") as dst:
            for part in PARTS:
                download(part, dst, token)
        if sha256(model_zip) != MODEL_ZIP_SHA:
            raise ValueError("Reconstructed archive differs from original Actions digest")
        extract_file(model_zip, "vocab.jrvbpe", staged / "vocab.jrvbpe")
        model_zip.unlink()
        corpus_zip = root / "corpus.zip"
        with corpus_zip.open("xb") as dst:
            download(CORPUS, dst, token)
        for name in ("manifest.json", "train.jrvtext", "validation.jrvtext"):
            extract_file(corpus_zip, name, staged / name)
        check_corpus(staged)
        staged.rename(output)
    print("PASS input archives verified and prepared", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    token = os.environ.get("JARVIS_GITHUB_TOKEN")
    if not token:
        p.error("Set JARVIS_GITHUB_TOKEN using the remote runtime's secret store (never in notebook text)")
    prepare(args.output, token)
