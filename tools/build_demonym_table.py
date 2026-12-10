
import argparse, json, sys, urllib.parse, urllib.request
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--endpoint", required=True); ap.add_argument("--out", default="indexes/demonyms_en.json")
a = ap.parse_args()
Q = """PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?c ?d ?l WHERE { ?c wdt:P1549 ?d . FILTER(LANG(?d) = "en")
  OPTIONAL { ?c rdfs:label ?l . FILTER(LANG(?l) = "en") } }"""
req = urllib.request.Request(a.endpoint, data=urllib.parse.urlencode({"query": Q}).encode("utf-8"),
                             headers={"Accept": "application/sparql-results+json"})
with urllib.request.urlopen(req, timeout=300) as r:
    rows = json.loads(r.read().decode("utf-8"))["results"]["bindings"]
tab = {}
for b in rows:
    qid = b["c"]["value"].rsplit("/", 1)[-1]
    key = b["d"]["value"].strip().lower()
    if not key or not qid.startswith("Q"):
        continue
    lst = tab.setdefault(key, [])
    if all(x["id"] != qid for x in lst):
        lst.append({"id": qid, "label": (b.get("l") or {}).get("value", "")})
for lst in tab.values():
    lst.sort(key=lambda x: int(x["id"][1:]))
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(tab, ensure_ascii=False, indent=0), encoding="utf-8")
multi = sum(1 for v in tab.values() if len(v) > 1)
print(f"OK: {len(tab)} δημώνυμα ({multi} με >1 υποψήφιο), {sum(len(v) for v in tab.values())} ζεύγη -> {out}")
