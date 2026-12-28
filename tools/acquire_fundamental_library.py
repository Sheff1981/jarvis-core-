"""Discover and stage Russian Wikisource texts; never auto-approve rights."""
import json, pathlib, time, urllib.parse, urllib.request, subprocess, sys
ROOT=pathlib.Path(sys.argv[1])
ROOT.mkdir(parents=True,exist_ok=True)
API="https://ru.wikisource.org/w/api.php?"
QUERIES=["учебник русский язык","грамматика русского языка","арифметика","геометрия","алгебра","физика","химия","естествознание","Ушинский","Толстой","Перельман","Ломоносов"]
def search(q):
    params=dict(action="query",list="search",srsearch=q,srnamespace=0,srlimit=50,format="json")
    req=urllib.request.Request(API+urllib.parse.urlencode(params),headers={"User-Agent":"JARVIS-Research-Pilot/0.1 (educational corpus acquisition)"})
    with urllib.request.urlopen(req,timeout=30) as r:
        return json.loads(r.read(2*1024*1024))["query"]["search"]
def main():
    seen=set()
    count=0
    with (ROOT/"manifest.jsonl").open("x",encoding="utf-8") as manifest:
        for q in QUERIES:
            try:
                rows=search(q)
            except Exception as e:
                print("SEARCH FAILED",q,str(e),flush=True)
                time.sleep(30)
                continue
            for row in rows:
                if count>=100: break
                pid=row["pageid"]
                if pid in seen: continue
                seen.add(pid)
                dest=ROOT/(str(pid)+".txt")
                p=subprocess.run([sys.executable,str(pathlib.Path(__file__).with_name("acquire_wikisource_pilot.py")),row["title"],str(dest)],capture_output=True,text=True,timeout=60)
                if p.returncode==0:
                    record=json.loads(p.stdout)
                    record.update(file=dest.name,discovery_query=q,training_approved=False)
                    manifest.write(json.dumps(record,ensure_ascii=False)+"\n")
                    manifest.flush()
                    count+=1
                else:
                    print("SKIP",row["title"],flush=True)
                time.sleep(10)
            if count>=100: break
    print("STAGED",count,flush=True)
    if not count: raise SystemExit(1)
if __name__=="__main__": main()
