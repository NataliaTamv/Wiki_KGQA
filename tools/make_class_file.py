import argparse, csv, json, re, sys
from collections import Counter
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--source", choices=["gold", "llm", "knn"], required=True)
ap.add_argument("--dev", default="data/en_no_mentions_dev.json"); ap.add_argument("--preds", default="results/hop_classifier_preds.json")
ap.add_argument("--csv", default="results/hop_knn_dev.csv"); ap.add_argument("--t1", type=float, default=2.5); ap.add_argument("--t2", type=float, default=4.0)
ap.add_argument("-o", "--out", required=True)
a = ap.parse_args()
for p in (a.dev, a.preds, a.csv):
    if "test" in Path(p).name.lower():
        sys.exit("Δεν χρησιμοποιούμε το test set.")

def n_props(s):
    body = re.sub(r"#[^\n]*", "", s or ""); n = 0
    for m in re.finditer(r"(?:wdt|p|ps|pq):P\d+[?*+]?(?:\s*/\s*(?:wdt|p|ps|pq):P\d+[?*+]?)*", body):
        n += 1 + m.group(0).count("/")
    return n
def cls(n): return "1" if n <= 1 else ("2-3" if n <= 3 else "4+")
def qt(d):
    q = d["question"]
    if isinstance(q, list): q = q[0]
    if isinstance(q, dict): q = q.get("string") or next(iter(q.values()))
    return q

out = {}
if a.source == "gold":
    for d in json.loads(Path(a.dev).read_text(encoding="utf-8"))["questions"]:
        out[qt(d)] = cls(n_props(d.get("sparql", "")))
elif a.source == "llm":
    for k, v in json.loads(Path(a.preds).read_text(encoding="utf-8")).items():
        if k.startswith("dev|") and v in ("1", "2-3", "4+"):
            out[k[4:]] = v
else:
    for r in csv.DictReader(open(a.csv, encoding="utf-8")):
        m = float(r["mean_n"]); out[r["question"]] = "1" if m < a.t1 else ("2-3" if m < a.t2 else "4+")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(out)} ερωτήσεις -> {a.out}   κατανομή: {dict(Counter(out.values()))}")
