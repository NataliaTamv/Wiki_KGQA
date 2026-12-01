#!/usr/bin/env python3
"""
Φτιάχνει σταθερό τυχαίο υποσύνολο των training questions στη μορφή που διαβάζει το run_example.py
(λίστα με question, gold_answers, gold_sparql). Δεν χρειάζεται endpoint: οι απαντήσεις υπάρχουν ήδη στο training αρχείο ("answers").
Μπαίνει στο tools/.

    python tools/make_train_subset.py --n 200 --seed 1 --out data/train_subset_200.json
    python tools/make_train_subset.py --n 200 --exclude-dev data/en_no_mentions_dev.json   # αποκλείει ερωτήσεις που υπάρχουν και στο dev
"""
import argparse, json, random


def load(path):
    raw = json.load(open(path, encoding="utf-8"))
    out = []
    for q in raw["questions"]:
        en = [x["string"] for x in q.get("question", []) if x.get("language") == "en"]
        if not en:
            continue
        ans = q.get("answers")
        if ans is None or q.get("sparql") is None:
            continue
        out.append({"question": en[0], "gold_answers": [str(a) for a in ans], "gold_sparql": q["sparql"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/en_no_mentions_train.json")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--exclude-dev", default=None)
    a = ap.parse_args()
    data = load(a.train)
    if a.exclude_dev:
        dev = {x["question"] for x in load(a.exclude_dev)}
        data = [x for x in data if x["question"] not in dev]
    seen, uniq = set(), []
    for x in data:               # ίδιο κείμενο ερώτησης δύο φορές -> κρατάμε μία
        if x["question"] not in seen:
            seen.add(x["question"]); uniq.append(x)
    random.Random(a.seed).shuffle(uniq)
    sub = uniq[:a.n]
    out = a.out or f"data/train_subset_{len(sub)}.json"
    json.dump(sub, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Διαθέσιμες: {len(uniq)}  ->  γράφτηκαν {len(sub)} στο {out}")


if __name__ == "__main__":
    main()
