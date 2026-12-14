
import json, statistics, sys
KEYS = ["endpoint_queries", "endpoint_seconds", "pool_queries", "pool_logical_queries", "pool_seconds", "wall_seconds"]
for p in sys.argv[1:]:
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    costs = [(r.get("diag") or {}).get("cost") for r in rows]
    costs = [c for c in costs if c]
    f1 = sum(r.get("f1", 0) for r in rows) / max(1, len(rows))
    print(f"\n{p}: {len(rows)} ερωτήσεις, με cost: {len(costs)}, μέσο F1 {f1:.3f}")
    for k in KEYS:
        v = [c[k] for c in costs if k in c]
        if v:
            print(f"  {k:<22} mean {statistics.mean(v):>9.1f}   median {statistics.median(v):>9.1f}   sum {sum(v):>10.1f}")
