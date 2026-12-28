"""Record language and dialogue metrics separately; never promote on narrow exams."""
import json
import math
import os
import re
import sys
from pathlib import Path

def report(root,start,parent_run,steps=40,previous=None):
    if steps<10 or steps>240 or steps%10: raise ValueError('Invalid round size')
    log=(root/"training.txt").read_text()
    def metrics(phase):
        m=re.findall(rf"^FOUNDATION_{phase} loss=(\S+) accuracy=(\S+) tokens=(\d+) perplexity=(\S+)$",log,re.M)
        if len(m)!=1: raise ValueError("Missing or repeated validation")
        loss,acc,n,ppl=m[0]
        d=dict(loss=float(loss),accuracy=float(acc),tokens=int(n),perplexity=float(ppl))
        if not all(math.isfinite(x) for x in d.values()) or n=="0": raise ValueError("Invalid metrics")
        return d
    before,after=metrics("BEFORE"),metrics("AFTER")
    old=[]
    for phase in ("BEFORE","AFTER"):
        m=re.findall(rf"^DIALOGUE_{phase} \(([^,]+), ([^,]+), (\d+)\)$",log,re.M)
        if len(m)!=1: raise ValueError("Missing dialogue metrics")
        old.append(dict(loss=float(m[0][0]),accuracy=float(m[0][1]),tokens=int(m[0][2])))
    exam={}
    for phase in ("EXAM_BEFORE","EXAM"):
        rows=re.findall(rf'^{phase} question=(.*?) generated=.*? exact=(true|false) status=.*$',log,re.M)
        if len(rows)!=12: raise ValueError("Incomplete retention audit")
        exam[phase]=dict(rows)
    lost=[q for q,ok in exam["EXAM_BEFORE"].items() if ok=="true" and exam["EXAM"].get(q)!="true"]
    end,offset,index,replay=map(int,(root/"foundation_cursor.txt").read_text().split())
    if end!=start+steps or before["tokens"]!=after["tokens"] or old[0]["tokens"]!=old[1]["tokens"]: raise ValueError("Inconsistent report")
    m=re.findall(r"^FOUNDATION_COUNTS text_windows=(\d+) text_targets=(\d+) replay_targets=(\d+) completed_documents=(\d+)$",log,re.M)
    if len(m)!=1: raise ValueError("Missing token counters")
    windows,tokens,replay_tokens,docs=map(int,m[0])
    if windows!=steps*9//10 or min(tokens,replay_tokens)<=0: raise ValueError("Unexpected update mix")
    cumulative={"text_targets":0,"replay_targets":0,"completed_documents":0,"text_windows":0,"updates":0}
    if previous is not None and (previous/"foundation.json").exists():
        parent=json.loads((previous/"foundation.json").read_text())
        if parent["end"]!=start: raise ValueError("Parent report step mismatch")
        cumulative.update(parent.get("cumulative",{k:parent.get(k,0) for k in cumulative}))
    for k,v in (("text_targets",tokens),("replay_targets",replay_tokens),("completed_documents",docs),("text_windows",windows),("updates",steps)):
        cumulative[k]+=v
    state=dict(schema=1,start=start,end=end,updates=steps,cumulative=cumulative,foundation_before=before,foundation_after=after,
               text_windows=windows,text_targets=tokens,replay_targets=replay_tokens,completed_documents=docs,
               dialogue_before=old[0],dialogue_after=old[1],lost_verified_answers=lost,
               language_improved=after["loss"]<before["loss"],
               dialogue_retained=not lost and old[1]["loss"]<=old[0]["loss"]*1.05 and old[1]["accuracy"]>=old[0]["accuracy"])
    (root/"foundation.json").write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n")
    (root/"manifest.txt").write_text(f"state=experimental_foundation\nsteps={end}\nparent_step={start}\nparent_run={parent_run}\nrun_id={os.environ['GITHUB_RUN_ID']}\ncode_sha={os.environ['GITHUB_SHA']}\n")
    print(json.dumps(state,ensure_ascii=False),flush=True)

if __name__=="__main__":
    report(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 40,Path(sys.argv[5]) if len(sys.argv)>5 else None)
