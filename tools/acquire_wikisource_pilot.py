"""Download individually reviewed Wikisource pages into local staging; no automatic admission."""
import argparse
import hashlib
import json
import pathlib
import time
import urllib.parse
import urllib.request

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("title")
    p.add_argument("output", type=pathlib.Path)
    a = p.parse_args()
    query = urllib.parse.urlencode(dict(action="query", prop="extracts", explaintext=1, redirects=1, titles=a.title, format="json", formatversion=2))
    url = "https://ru.wikisource.org/w/api.php?" + query
    request = urllib.request.Request(url, headers={"User-Agent": "JARVIS-Research-Pilot/0.1 (educational corpus acquisition)"})
    with urllib.request.urlopen(request, timeout=30) as response:
        if urllib.parse.urlsplit(response.geturl()).hostname != "ru.wikisource.org":
            raise ValueError("Unexpected response host")
        raw = response.read(2*1024*1024+1)
    if len(raw)>2*1024*1024:
        raise ValueError("Response exceeds budget")
    pages=json.loads(raw)["query"]["pages"]
    if len(pages)!=1 or pages[0].get("missing"):
        raise ValueError("Page not found")
    page=pages[0]
    data=page.get("extract","").strip().encode("utf-8")
    if not data or len(data)>65536:
        raise ValueError("Empty or oversized text; review manually")
    with a.output.open("xb") as f:
        f.write(data)
    print(json.dumps(dict(title=page["title"],pageid=page["pageid"],source_url="https://ru.wikisource.org/wiki/"+urllib.parse.quote(page["title"].replace(" ","_")),retrieved_unix_seconds=int(time.time()),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),review_status="PENDING"),ensure_ascii=False))

if __name__=="__main__":
    main()
