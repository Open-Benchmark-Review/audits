"""Implied question count per task, n = p(1-p)/se^2, from benchmarks-v3.json, across models (median, IQR).
python3 -I scorer_implied_n.py BENCH_V3"""
import json, sys, statistics as st
d = json.load(open(sys.argv[1]))
keys = [t["key"] for t in d["tasks"]]
for k in keys:
    ns = []
    for m, e in d["models"].items():
        v = e["scores"].get(k)
        if not v or v[1] in (None, 0) or v[0] in (None, 0, 100): continue
        p, se = v[0]/100, v[1]/100
        ns.append(p*(1-p)/se**2)
    if ns:
        q = st.quantiles(ns, n=4)
        print(f"{k:28s} median n {st.median(ns):8.0f}  IQR {q[0]:.0f}-{q[2]:.0f}  (models {len(ns)})")
