import argparse, csv, json, re
from collections import Counter, defaultdict
ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--manifest")
x = ap.parse_args()
load = lambda p: {r["question"]: r for r in map(json.loads, filter(None, (l.strip() for l in open(p, encoding="utf-8"))))}
A, B = load(x.a), load(x.b)
strat = {}
if x.manifest:
    for r in csv.DictReader(open(x.manifest, encoding="utf-8")):
        strat[r.get("question")] = r.get("stratum") or r.get("group") or "?"
qs = [q for q in A if q in B]
print(f"κοινές ερωτήσεις: {len(qs)}   μέσο F1  A={sum(A[q]['f1'] for q in qs)/len(qs):.3f}  B={sum(B[q]['f1'] for q in qs)/len(qs):.3f}")
if strat:
    g = defaultdict(list)
    for q in qs: g[strat.get(q, "?")].append(q)
    for k in sorted(g): print(f"  στρώμα {k} (n={len(g[k])}):  A={sum(A[q]['f1'] for q in g[k])/len(g[k]):.3f}  B={sum(B[q]['f1'] for q in g[k])/len(g[k]):.3f}")
print("\nΕρωτήσεις με διαφορά F1 > 0.01:")
nd = 0
for q in qs:
    d = B[q]["f1"] - A[q]["f1"]
    if abs(d) > 0.01:
        nd += 1; print(f"  {A[q]['f1']:.3f} -> {B[q]['f1']:.3f}  {q}")
print(f"  ({nd} από {len(qs)})")
print("\nSPARQL ίδιο ανάμεσα στα δύο runs:", sum(1 for q in qs if (A[q].get('sparql') or '') == (B[q].get('sparql') or '')), "από", len(qs))
for tag, R in (("A", A), ("B", B)):
    cnt = Counter(); used = 0; qs_deep = 0
    for q in qs:
        items = (R[q].get("diag", {}).get("cost", {}) or {}).get("pool_items") or []
        deep = [i for i in items if (i.get("hops") or 0) >= 3]
        cnt.update(i.get("hops") for i in items)
        if deep:
            qs_deep += 1
            props = lambda s: set(re.findall(r"P\d+", s or ""))
            if any(props(i["pattern"]) <= props(R[q].get("sparql")) for i in deep): used += 1
    if cnt:
        print(f"\nRun {tag}: items στο prompt ανά βάθος: {dict(cnt)};  ερωτήσεις με hop≥3 item: {qs_deep};  απ' αυτές το τελικό SPARQL περιέχει όλα τα properties ενός hop≥3 pattern: {used}")
