"""Recompute site leaderboard per-agent mean +- SE (benchmarks, v3) and weighted test BPB.
python3 -I scorer_site_agg.py RUNS_JSON BENCH_V3_JSON"""
import json, sys, math, statistics as st
runs = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))["models"]
MIX = {"science": .3, "code": .3, "encyclopedia": .2, "news": .1, "fiction": .1}
LINK_ONLY = {"meta/muse-wonder-full-1.0"}
lb = [r for r in runs if not r.get("ablation") and not r.get("archived")]
by = {}
for r in lb:
    d = r["score"]["domains"]
    wb = sum(MIX[k]*d[k] for k in MIX)
    eq = sum(d[k] for k in MIX)/5
    by.setdefault(r["agent"]["model"], []).append((r.get("seed"), r["id"], b[r["id"]]["combined"][0], b[r["id"]]["combined"][1], wb, r["score"]["test_bpb"], eq))
print("leaderboard runs (not ablation/archived):", len(lb))
rows = []
for a, xs in by.items():
    xs.sort()
    v = [x[2] for x in xs]; n = len(v)
    m = sum(v)/n; se = st.stdev(v)/math.sqrt(n) if n > 1 else float("nan")
    sd = st.stdev(v) if n > 1 else float("nan")
    wb = sum(x[4] for x in xs)/n
    qse = math.sqrt(sum(x[3]**2 for x in xs))/n
    rows.append((m, a, n, se, sd, wb, qse, xs))
rows.sort(reverse=True)
for m, a, n, se, sd, wb, qse, xs in rows:
    tag = " (LINK-ONLY)" if a in LINK_ONLY else ""
    print(f"{a}{tag}: n={n} bench mean {m:.2f} +- SE {se:.2f} (seed SD {sd:.2f}; question-sampling SE of mean {qse:.2f}); weighted BPB mean {wb:.4f}")
    for s, i, c, cse, w, tb, eq in xs:
        print(f"    seed {s} {i}: bench {c:.2f} (q-SE {cse}) wBPB {w:.4f} test_bpb(plain) {tb:.4f} recomputed-equal-mean {eq:.6f}")
# ranking under alternate BPB weightings
print("\nAgent rank by weighted BPB vs plain-mean BPB:")
alt = []
for m, a, n, se, sd, wb, qse, xs in rows:
    if a in LINK_ONLY: continue
    alt.append((a, wb, sum(x[5] for x in xs)/n))
for k, lab in ((1, "weighted"), (2, "plain")):
    print(lab, [x[0].split('/')[-1] for x in sorted(alt, key=lambda x: x[k])])
