"""Resolve a saved foundation checkpoint or migrate a validated dialogue parent."""
import json
import re
import subprocess
import sys
from train_135m_recovery import resolve

def pages(endpoint):
    return json.loads(subprocess.check_output(["gh","api","--paginate","--slurp",endpoint], text=True))

def main(repo, current, output):
    # This workflow is identified by its immutable path through the run list.
    runs = [r for page in pages(f"repos/{repo}/actions/runs?branch=feature%2Fnative-model-init&per_page=100")
            for r in page["workflow_runs"] if str(r["id"]) != current and r["status"]=="completed"
            and r["path"].split("@")[0]==".github/workflows/native-135m-foundation.yml"]
    saved=[]
    for run in runs:
        artifacts=[a for page in pages(f"repos/{repo}/actions/runs/{run['id']}/artifacts?per_page=100") for a in page["artifacts"]]
        for marker in artifacts:
            m=re.fullmatch(r"jarvis-foundation-saved-(\d+)", marker["name"])
            if m:
                step=int(m[1])
                name=f"jarvis-135m-foundation-{step}"
                weights=next((x for x in artifacts if x["name"]==name),None)
                saved.append((step,run["id"],name,not marker["expired"] and weights is not None and not weights["expired"]))
    if not saved:
        resolve(repo,current,output)
        with open(output,"a") as f: f.write("kind=dialogue\n")
        return
    step,run,name,available=max(saved)
    if not available:
        raise RuntimeError(f"Restore foundation archive at step {step} before training; no silent reset")
    with open(output,"a") as f: f.write(f"step={step}\nrun={run}\nartifact={name}\nkind=foundation\n")
    print(f"FOUNDATION_PARENT step={step} run={run}")

if __name__=="__main__":
    main(*sys.argv[1:])
