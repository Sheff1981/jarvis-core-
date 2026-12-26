"""Find candidate page titles for human review."""
import argparse
import json
import urllib.parse
import urllib.request

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    args = parser.parse_args()
    query = urllib.parse.urlencode(dict(action="query", list="search", srsearch=args.query, srnamespace=0, srlimit=10, format="json", formatversion=2))
    request = urllib.request.Request("https://ru.wikisource.org/w/api.php?" + query, headers={"User-Agent":"JARVIS-Research-Pilot/0.1 (educational corpus acquisition)"})
    with urllib.request.urlopen(request, timeout=30) as response:
        if urllib.parse.urlsplit(response.geturl()).hostname != "ru.wikisource.org":
            raise ValueError("Unexpected response host")
        raw = response.read(262145)
    if len(raw)>262144:
        raise ValueError("Response exceeds budget")
    result=json.loads(raw)
    print(json.dumps([{"title":row["title"],"pageid":row["pageid"],"review_status":"PENDING"} for row in result["query"]["search"]],ensure_ascii=False))

if __name__=="__main__":
    main()
