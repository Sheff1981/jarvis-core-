"""Download individually reviewed Wikisource pages into local staging; no automatic admission."""
import argparse
import hashlib
from html.parser import HTMLParser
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
    query = urllib.parse.urlencode(dict(action="parse", page=a.title, prop="text|revid", redirects=1, format="json", formatversion=2))
    url = "https://ru.wikisource.org/w/api.php?" + query
    request = urllib.request.Request(url, headers={"User-Agent": "JARVIS-Research-Pilot/0.1 (educational corpus acquisition)"})
    with urllib.request.urlopen(request, timeout=30) as response:
        if urllib.parse.urlsplit(response.geturl()).hostname != "ru.wikisource.org":
            raise ValueError("Unexpected response host")
        raw = response.read(2*1024*1024+1)
    if len(raw)>2*1024*1024:
        raise ValueError("Response exceeds budget")
    payload=json.loads(raw)
    if "error" in payload:
        raise ValueError(str(payload["error"]))
    page=payload["parse"]
    class Prose(HTMLParser):
        def __init__(self):
            super().__init__()
            self.parts=[]
            self.depth=0
        def handle_starttag(self,tag,attrs):
            if tag in ("p","blockquote"):
                self.depth+=1
        def handle_endtag(self,tag):
            if tag in ("p","blockquote") and self.depth:
                self.depth-=1
                self.parts.append("\n")
        def handle_data(self,data):
            if self.depth:
                self.parts.append(data)
    parser=Prose()
    parser.feed(page["text"])
    data="".join(parser.parts).strip().encode("utf-8")
    if not data:
        raise ValueError("No paragraph text extracted")
    if len(data)>65536:
        raise ValueError(f"Extracted text exceeds document budget: {len(data)} bytes")
    with a.output.open("xb") as f:
        f.write(data)
    print(json.dumps(dict(title=page["title"],pageid=page["pageid"],revision=page["revid"],source_url="https://ru.wikisource.org/wiki/"+urllib.parse.quote(page["title"].replace(" ","_")),retrieved_unix_seconds=int(time.time()),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),review_status="PENDING"),ensure_ascii=False))

if __name__=="__main__":
    main()
