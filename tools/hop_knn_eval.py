import argparse, csv, json, re, sys
from pathlib import Path


def n_props(sparql):
    body = re.sub(r"#[^\n]*", "", sparql or "")
    n = 0
    for m in re.finditer(r"(?:wdt|p|ps|pq):P\d+[?*+]?(?:\s*/\s*(?:wdt|p|ps|pq):P\d+[?*+]?)*", body):
        n += 1 + m.group(0).count("/")
    return n


def qtext(d):
    q = d["question"]
    if isinstance(q, list):
        q = q[0]
    if isinstance(q, dict):
        q = q.get("string") or next(iter(q.values()))
    return q


def load(p):
    if "test" in Path(p).name.lower():
        sys.exit("Δεν χρησιμοποιούμε το test set.")
    data = json.loads(Path(p).read_text(encoding="utf-8"))
    return [{"question": qtext(d), "sparql": d.get("sparql", "")} for d in (data["questions"] if isinstance(data, dict) else data)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/en_no_mentions_train.json")
    ap.add_argument("--dev", default="data/en_no_mentions_dev.json")
    ap.add_argument("--split", choices=["dev", "train"], default="dev")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--run", default="", help="jsonl αποτελεσμάτων (π.χ. run E) για σύγκριση με τις αποτυχίες")
    ap.add_argument("--out", default="results/hop_knn_dev.csv")
    a = ap.parse_args()

    sys.path.insert(0, str(Path.cwd()))
    from scripts.few_shot_selector import load_training_file, select_top_k
    train_fs = load_training_file(a.train, language="en")      # ίδια δομή με αυτή που χρησιμοποιεί το pipeline
    target = load(a.dev if a.split == "dev" else a.train)

    fails = {}
    if a.run:
        for l in open(a.run, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                fails[r["question"]] = r.get("f1", 0.0)

    rows = []
    for i, t in enumerate(target):
        k = a.k + (1 if a.split == "train" else 0)
        ex = select_top_k(t["question"], train_fs, k)
        if a.split == "train":
            ex = [e for e in ex if e["question"] != t["question"]][: a.k]
        ns = [n_props(e["sparql"]) for e in ex]
        rows.append({"question": t["question"], "gold_n": n_props(t["sparql"]), "mean_n": sum(ns) / max(1, len(ns)),
                     "max_n": max(ns or [0]), "share4": sum(1 for x in ns if x >= 4) / max(1, len(ns)),
                     "f1": fails.get(t["question"])})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(target)}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    pos = [r for r in rows if r["gold_n"] >= 4]
    print(f"\nsplit={a.split} n={len(rows)}  σύνθετες (gold >= 4 properties): {len(pos)}")
    print("Κανόνας: μέσος αριθμός properties των few-shot >= T")
    print(f"{'T':>5} {'ενεργοπ.':>9} {'recall':>7} {'precision':>10}" + ("   αποτυχία(ενεργ.)  αποτυχία(υπόλοιπα)" if fails else ""))
    for T in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
        act = [r for r in rows if r["mean_n"] >= T]
        tp = sum(1 for r in act if r["gold_n"] >= 4)
        line = f"{T:>5} {len(act) / len(rows):>8.0%} {tp / max(1, len(pos)):>8.2f} {tp / max(1, len(act)):>10.2f}"
        if fails:
            fa = [r for r in act if r["f1"] is not None]
            fo = [r for r in rows if r["mean_n"] < T and r["f1"] is not None]
            fr = lambda xs: (sum(1 for r in xs if r["f1"] < 1) / len(xs)) if xs else float("nan")
            line += f"   {fr(fa):>12.0%} (n={len(fa)})   {fr(fo):>9.0%} (n={len(fo)})"
        print(line)
    mean_pos = sum(r["mean_n"] for r in pos) / max(1, len(pos))
    neg = [r for r in rows if r["gold_n"] < 4]
    print(f"\nμέσο mean_n: σύνθετες {mean_pos:.2f}  |  υπόλοιπες {sum(r['mean_n'] for r in neg) / max(1, len(neg)):.2f}")
    print("->", a.out)


if __name__ == "__main__":
    main()
