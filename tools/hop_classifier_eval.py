import argparse, json, random, re, sys
from collections import Counter
from pathlib import Path

CLASSES = ["1", "2-3", "4+"]


def n_props(sparql):
    body = re.sub(r"#[^\n]*", "", sparql or "")
    n = 0
    for m in re.finditer(r"(?:wdt|p|ps|pq):P\d+[?*+]?(?:\s*/\s*(?:wdt|p|ps|pq):P\d+[?*+]?)*", body):
        n += 1 + m.group(0).count("/")
    return n


def cls(n):
    return "1" if n <= 1 else ("2-3" if n <= 3 else "4+")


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
    items = data["questions"] if isinstance(data, dict) else data
    out = []
    for d in items:
        n = n_props(d.get("sparql", ""))
        out.append({"id": d.get("id"), "question": qtext(d), "n_props": n, "hop_class": cls(n), "_raw": d})
    return data, out


def cmd_label(a):
    for p in (a.train, a.dev):
        data, items = load(p)
        c = Counter(i["hop_class"] for i in items)
        print(f"{p}: {len(items)} ερωτήσεις  " + "  ".join(f"{k}: {c.get(k, 0)}" for k in CLASSES))
        raw = data["questions"] if isinstance(data, dict) else data
        for d, i in zip(raw, items):
            d["n_props"], d["hop_class"] = i["n_props"], i["hop_class"]
        out = Path(p).with_name(Path(p).stem + "_hops.json")
        out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print("  ->", out)


SYSTEM = "You classify how complex the knowledge-graph query for a question will be. Answer with one label only."
INSTR = ("Classify the question by how many distinct Wikidata properties its SPARQL query needs "
         "(count each relation, each type/class check, each qualifier or each step of a property chain separately).\n"
         "Labels: 1 (a single direct relation), 2-3 (two or three properties, e.g. one relation plus a type filter or a short chain), "
         "4+ (four or more: chains through intermediate items, qualifiers, aggregation with several conditions).\n"
         "Answer with exactly one of: 1, 2-3, 4+.\n")


def build_prompt(q, shots):
    ex = "\n".join(f"Question: {s['question']}\nLabel: {s['hop_class']}\n" for s in shots)
    return f"{INSTR}\nExamples:\n{ex}\nQuestion: {q}\nLabel:"


def parse(txt):
    t = (txt or "").strip()
    m = re.search(r"4\s*\+|2\s*-\s*3|\b1\b", t)
    if not m:
        return None
    s = m.group(0).replace(" ", "")
    return s if s in CLASSES else None


def cmd_eval(a):
    sys.path.insert(0, str(Path.cwd()))
    from scripts.llm_client import call_llm, use_llm
    _, train = load(a.train)
    _, dev = load(a.dev)
    target = dev if a.split == "dev" else train
    if a.n:
        target = target[: a.n]
    rnd = random.Random(0)
    by = {c: [t for t in train if t["hop_class"] == c] for c in CLASSES}
    cache_p = Path(a.out)
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    per = max(1, a.k // len(CLASSES))

    def run():
        for i, t in enumerate(target):
            key = f"{a.split}|{t['question']}"
            if key in cache:
                continue
            shots = []
            for c in CLASSES:
                pool = [x for x in by[c] if x["question"] != t["question"]]
                shots += rnd.sample(pool, min(per, len(pool)))
            rnd.shuffle(shots)
            try:
                pred = parse(call_llm(build_prompt(t["question"], shots), system=SYSTEM, max_tokens=8))
            except Exception as e:
                print("LLM σφάλμα:", str(e)[:120]); pred = None
            cache[key] = pred
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(target)}"); cache_p.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    if a.model:
        with use_llm(a.model):
            run()
    else:
        run()
    cache_p.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    gold = [t["hop_class"] for t in target]
    pred = [cache.get(f"{a.split}|{t['question']}") for t in target]
    ok = sum(1 for g, p in zip(gold, pred) if g == p)
    maj = Counter(i["hop_class"] for i in train).most_common(1)[0][0]
    print(f"\nsplit={a.split} n={len(target)} accuracy={ok / len(target):.3f}   baseline (πάντα '{maj}'): "
          f"{sum(1 for g in gold if g == maj) / len(target):.3f}   χωρίς πρόβλεψη: {sum(1 for p in pred if p is None)}")
    print("confusion (γραμμές=gold, στήλες=pred):")
    print("        " + "".join(f"{c:>6}" for c in CLASSES) + "  None")
    for g in CLASSES:
        row = Counter(p for gg, p in zip(gold, pred) if gg == g)
        print(f"{g:>6}  " + "".join(f"{row.get(c, 0):>6}" for c in CLASSES) + f"  {row.get(None, 0):>4}")
    # πόσο συχνά χάνεται η σύνθετη κλάση (το κρίσιμο για το hop3)
    c4 = [(g, p) for g, p in zip(gold, pred) if g == "4+"]
    if c4:
        print(f"recall της '4+': {sum(1 for g, p in c4 if p == '4+') / len(c4):.2f}   "
              f"precision της '4+': {sum(1 for g, p in zip(gold, pred) if p == '4+' and g == '4+') / max(1, sum(1 for p in pred if p == '4+')):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["label", "eval"])
    ap.add_argument("--train", default="data/en_no_mentions_train.json")
    ap.add_argument("--dev", default="data/en_no_mentions_dev.json")
    ap.add_argument("--split", choices=["dev", "train"], default="dev")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--model", default="")
    ap.add_argument("--out", default="results/hop_classifier_preds.json")
    a = ap.parse_args()
    cmd_label(a) if a.cmd == "label" else cmd_eval(a)
