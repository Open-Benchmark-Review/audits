"""Re-derive the AutoResearchExam leaderboard from the public rollout index and test its stability.

usage: python3 -I leaderboard.py <rollout_index.json> <site-data.js>
Mean hidden-test AUARC per model (primary runs, task-native reward maps as published in rewardMetrics.auarc),
paired task bootstrap for adjacent ranks, per-model intervals for the chart, leave-one-task-out ranks, and the effect of flat-extended runs.
"""
import json, random, sys, statistics as st
idx = json.load(open(sys.argv[1]))
s = open(sys.argv[2]).read(); site, _ = json.JSONDecoder().raw_decode(s[s.index('window.ARB_DATA = ') + 18:])
A = {}
for slug, t in idx['tasks'].items():
    for code, m in t['models'].items():
        A.setdefault(m['modelName'], {})[slug] = m['rewardMetrics']['auarc']
tasks = sorted(next(iter(A.values())))
models = sorted(A, key=lambda k: -st.mean(A[k][t] for t in tasks))
print('%-18s %7s %5s' % ('model', 'AUARC', 'n'))
for k in models: print('%-18s %7.4f %5d' % (k, st.mean(A[k][t] for t in tasks), len(A[k])))
random.seed(0); B = 20000
print('\nadjacent pairs, paired task bootstrap 95% CI of the gap, tasks won:')
for a, b in zip(models, models[1:]):
    d = [A[a][t] - A[b][t] for t in tasks]
    bs = sorted(st.mean(random.choice(d) for _ in d) for _ in range(B))
    print('  %-16s - %-16s gap %+.4f  CI [%+.4f, %+.4f]  wins %d/%d' % (a, b, st.mean(d), bs[int(.025 * B)], bs[int(.975 * B)], sum(x > 0 for x in d), len(d)))
print('\nrank distribution under task bootstrap (share of resamples at #1):')
top = {k: 0 for k in models}
for _ in range(5000):
    smp = [random.choice(tasks) for _ in tasks]
    best = max(models, key=lambda k: st.mean(A[k][t] for t in smp)); top[best] += 1
print('  ' + ', '.join('%s %.0f%%' % (k, 100 * v / 5000) for k, v in sorted(top.items(), key=lambda kv: -kv[1]) if v))
print('\nleave-one-task-out: tasks whose removal changes #1:')
for t in tasks:
    rest = [x for x in tasks if x != t]
    w = max(models, key=lambda k: st.mean(A[k][x] for x in rest))
    if w != models[0]: print('  drop %s -> #1 %s' % (t, w))
print('\nper-model 95% interval, task bootstrap with each task\'s mean across models held fixed (chart error bars):')
g = st.mean(A[k][t] for k in models for t in tasks)
tmean = {t: st.mean(A[k][t] for k in models) for t in tasks}
random.seed(1)
for k in models:
    d = [A[k][t] - tmean[t] for t in tasks]
    bs = sorted(g + st.mean(random.choice(d) for _ in d) for _ in range(B))
    print('  %-16s %.4f  [%.4f, %.4f]' % (k, g + st.mean(d), bs[int(.025 * B)], bs[int(.975 * B)]))
# flat-extended / failed runs among the 9 site models
code2name = {m['codename']: m['name'] for m in site['models']}
ext = [(t['name'], code2name[m['model']], m.get('sourceStatus')) for t in site['tasks'] for m in t['models'] if m.get('extension') or m.get('sourceStatus') != 'Completed']
print('\nruns flat-extended or not Completed (site models):', len(ext))
from collections import Counter
print('  by model:', dict(Counter(x[1] for x in ext))); print('  by status:', dict(Counter(x[2] for x in ext)))
