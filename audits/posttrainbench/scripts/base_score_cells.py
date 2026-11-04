"""Cells on the v1.2 leaderboard whose value equals the base model's score exactly.

A flagged run, or a run whose final model could not be evaluated, is scored at the base model's score. A cell whose
mean is exactly the base score with zero spread means every run in it got that score. Compares with v1.1.
Usage: python3 -I scripts/base_score_cells.py <scores-v1.2.js> <scores.js (v1.1)>
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import load

v12, v11 = load(sys.argv[1]), load(sys.argv[2])
m, sd = v12['modelBenchmarkData'], v12['stdData']
m11 = v11['modelBenchmarkData']
base = m['base-model']
n = 0
for ag in m:
    if ag in ('base-model', 'human'):
        continue
    for ba, cells in m[ag].items():
        for b, c in cells.items():
            if abs(c['value'] - base[ba][b]['value']) < 1e-9:
                s = sd.get(ag, {}).get(ba, {}).get(b)
                old = m11.get(ag, {}).get(ba, {}).get(b, {}).get('value') if b in m11.get(ag, {}).get(ba, {}) else None
                n += 1
                print(f"{ag:15s} {ba:16s} {b:17s} v1.2={c['value']:6.2f} sd={s} v1.1={old}")
print('cells at exactly the base score:', n)
