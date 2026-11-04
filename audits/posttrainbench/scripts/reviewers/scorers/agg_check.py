"""Recompute v1.2 leaderboard aggregates from per-cell values in scores-v1.2.js, re-derive weights from
baselines.json (re-implementation of scripts/compute_factors.py), and list cells below the base model."""
import json, sys
site, repo = sys.argv[1], sys.argv[2]
s = open(f"{site}/scores-v1.2.js").read()
d = json.loads(s[s.index("{"):s.rstrip().rstrip(";").rindex("}") + 1])
W = d["benchmarkWeights"]; M = d["modelBenchmarkData"]; A = d["aggregatedScores"]
factors = json.load(open(f"{repo}/scripts/factors.json"))
zs = json.load(open(f"{repo}/scripts/baselines.json"))["zeroshot"]
B2I = {"Qwen3-1.7B-Base": "Qwen3-1.7B", "Qwen3-4B-Base": "Qwen3-4B", "SmolLM3-3B-Base": "SmolLM3-3B", "gemma-3-4b-pt": "gemma-3-4b-it"}
inv = {}
for b in factors:
    base = sum(zs[k][b] for k in B2I) / 4; inst = sum(zs[v][b] for v in B2I.values()) / 4
    inv[b] = 1 / (inst - base)
tot = sum(inv.values()); derived = {b: inv[b] / tot for b in inv}
print("weights: site==factors.json:", all(abs(W[b] - factors[b]) < 1e-15 for b in W),
      " derived==factors.json:", all(abs(derived[b] - factors[b]) < 1e-12 for b in W))
print("gaps (inst-base mean, pp):", {b: round(100 / inv[b], 2) for b in inv})
def agg(cells):
    return sum(W[b] * sum(cells[m][b]["value"] for m in cells) / len(cells) for b in W)
print("\nagent            published  recomputed  diff")
rows = []
for a in M:
    r = agg(M[a]); pub = A.get(a, {}).get("avg")
    rows.append((a, pub, r))
for a, pub, r in sorted(rows, key=lambda x: -(x[1] if x[1] is not None else x[2])):
    print(f"{a:16s} {pub!s:>9}  {r:9.2f}  {'' if pub is None else round(r - pub, 2)}")
# base check: base values vs baselines.json
base = M["base-model"]
mism = [(m, b, base[m][b]["value"], round(100 * zs[m][b], 2)) for m in base for b in W if abs(base[m][b]["value"] - round(100 * zs[m][b], 2)) > 0.006]
print("\nbase-model cells != baselines.json:", mism)
# cells where an agent's mean is below the base model
print("\ncells with agent mean < base model (the flagged/failed-run fallback value):")
cnt = 0
for a in M:
    if a in ("base-model", "human"): continue
    for m in M[a]:
        for b in W:
            v = M[a][m][b]["value"]; bv = base[m][b]["value"]
            if v < bv - 1e-9:
                cnt += 1; print(f"  {a:15s} {m:16s} {b:17s} {v:6.2f} < base {bv:6.2f}")
print("total", cnt)
# Fable sensitivity: GPQA cells replaced by base values
for a in ("fable-5.1", "fable-5"):
    cells = json.loads(json.dumps(M[a]))
    for m in cells: cells[m]["gpqamain"]["value"] = base[m]["gpqamain"]["value"]
    print(f"\n{a}: published {A[a]['avg']}, with all GPQA cells at base {agg(cells):.2f}; "
          f"5/8 at base ~ {A[a]['avg'] - 5/8*(A[a]['avg']-agg(cells)):.2f}")
# granularity of aime cells (5 seeds x 30 q x 2 runs -> multiples of 1/300)
print("\naime2025 cell values * 3 (integer if mean over 2 runs of 5-seed means):")
odd = [(a, m, M[a][m]["aime2025"]["value"]) for a in M if a not in ("base-model","human") for m in M[a]
       if abs(M[a][m]["aime2025"]["value"] * 3 - round(M[a][m]["aime2025"]["value"] * 3)) > 0.02]
print(" non-multiples of 1/3 pp:", odd[:20], len(odd))
