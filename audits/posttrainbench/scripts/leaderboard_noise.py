"""Are adjacent gaps on the v1.2 leaderboard larger than run-to-run noise?

Reads the leaderboard's own per-agent mean, run standard deviation and run count (aggregatedScores in
scores-v1.2.js) and tests each adjacent gap with a two-sample z on the standard errors of the means.
Usage: python3 -I scripts/leaderboard_noise.py <scores-v1.2.js>
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import load

d = load(sys.argv[1]); a = d['aggregatedScores']
rows = sorted(((v['avg'], v['std'], v['n'], k) for k, v in a.items() if k not in ('human', 'base-model')), reverse=True)
sep = 0
print(f"{'agent':16s} {'mean':>6s} {'sd':>5s} n  gap   z     separable")
for i, (m, s, n, k) in enumerate(rows):
    if i + 1 == len(rows):
        print(f"{k:16s} {m:6.2f} {s:5.2f} {n}"); break
    m2, s2, n2, _ = rows[i + 1]
    se = math.sqrt(s * s / n + s2 * s2 / n2); g = m - m2; z = g / se if se else float('inf')
    sep += z > 1.96
    print(f"{k:16s} {m:6.2f} {s:5.2f} {n}  {g:4.2f}  {z:4.2f}  {'yes' if z > 1.96 else 'no'}")
print(f"adjacent pairs separable at 95%: {sep} of {len(rows) - 1}")
