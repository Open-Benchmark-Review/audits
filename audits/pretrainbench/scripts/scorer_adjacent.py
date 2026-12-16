"""Welch t for adjacent agents on the site leaderboard (v3 bench and weighted BPB), n=3 seeds each.
python3 -I scorer_adjacent.py RUNS_JSON BENCH_V3"""
import json, sys, math, statistics as st
runs = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))["models"]
MIX = {"science": .3, "code": .3, "encyclopedia": .2, "news": .1, "fiction": .1}
lb = [r for r in runs if not r.get("ablation") and not r.get("archived") and r["agent"]["model"] != "meta/muse-wonder-full-1.0"]
by = {}
for r in lb:
    a = r["agent"]["model"].split("/")[-1]
    by.setdefault(a, {"bench": [], "bpb": []})
    by[a]["bench"].append(b[r["id"]]["combined"][0]); by[a]["bpb"].append(sum(MIX[k]*r["score"]["domains"][k] for k in MIX))
for key, rev in (("bench", True), ("bpb", False)):
    order = sorted(by, key=lambda a: st.mean(by[a][key]), reverse=rev)
    print(f"== {key}")
    for x, y in zip(order, order[1:]):
        X, Y = by[x][key], by[y][key]
        se = math.sqrt(st.variance(X)/len(X) + st.variance(Y)/len(Y))
        t = abs(st.mean(X) - st.mean(Y))/se
        print(f"  {x} ({st.mean(X):.4g}) vs {y} ({st.mean(Y):.4g}): diff {abs(st.mean(X)-st.mean(Y)):.3g}, Welch t {t:.2f}")
    if key == "bpb":
        for a in order: print(f"    {a}: SE of mean BPB {st.stdev(by[a][key])/math.sqrt(3):.4f}")
