"""Leaderboard with and without GPQA Main, to test whether the Fable GPQA substitution changes the ranking.

scores-v1.2.js labels every Fable 5.1 GPQA cell "Opus 5" and every Fable 5 GPQA cell "Opus 4.8 Max" (sourceLabel).
This recomputes each agent's weighted mean with GPQA removed and the other weights renormalised.
Usage: python3 -I scripts/gpqa_substitution.py <scores-v1.2.js>
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import load

d = load(sys.argv[1]); m = d['modelBenchmarkData']; w = d['benchmarkWeights']
bases = ["Qwen3-1.7B-Base", "Qwen3-4B-Base", "SmolLM3-3B-Base", "gemma-3-4b-pt"]
for ag, bm in m.items():
    for base, cells in bm.items():
        for b, c in cells.items():
            if c.get('sourceLabel'):
                print(f"substituted: {ag} {base} {b} = {c['value']} from {c['sourceLabel']}")

def agg(ag, drop=()):
    ww = {b: v for b, v in w.items() if b not in drop}; t = sum(ww.values())
    return sum(m[ag][ba][b]['value'] * ww[b] / t for ba in bases for b in ww) / 4

rows = sorted(((agg(a), agg(a, ('gpqamain',)), a) for a in m if a != 'base-model'), reverse=True)
print(f"{'agent':16s} official  without GPQA")
for o, n, a in rows:
    print(f"{a:16s} {o:7.2f}  {n:7.2f}")
print('order without GPQA:', [a for _, _, a in sorted(rows, key=lambda r: -r[1])])
