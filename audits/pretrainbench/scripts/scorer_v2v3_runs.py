"""Per-run rank change between site suite v2 (benchmarks.json) and v3 for leaderboard runs present in both.
python3 -I scorer_v2v3_runs.py RUNS_JSON SITE_V2 SITE_V3"""
import json, sys
runs = json.load(open(sys.argv[1])); v2 = json.load(open(sys.argv[2]))["models"]; v3 = json.load(open(sys.argv[3]))["models"]
lb = [r for r in runs if not r.get("ablation") and not r.get("archived") and r["id"] in v2]
c2 = {r["id"]: (v2[r["id"]]["combined"][0] if isinstance(v2[r["id"]]["combined"], list) else v2[r["id"]]["combined"]) for r in lb}
c3 = {r["id"]: v3[r["id"]]["combined"][0] for r in lb}
r2 = {k: i for i, k in enumerate(sorted(c2, key=lambda k: -c2[k]))}; r3 = {k: i for i, k in enumerate(sorted(c3, key=lambda k: -c3[k]))}
n = len(lb); d2 = sum((r2[k]-r3[k])**2 for k in r2)
print("runs", n, "spearman", round(1 - 6*d2/(n*(n*n-1)), 3))
name = {r["id"]: r["agent"]["model"].split("/")[-1] + " s" + str(r.get("seed")) for r in lb}
for k in sorted(r2, key=lambda k: abs(r2[k]-r3[k]), reverse=True)[:8]:
    print(f"  {name[k]} {k}: v2 {c2[k]:.2f} (rank {r2[k]+1}) -> v3 {c3[k]:.2f} (rank {r3[k]+1})")
