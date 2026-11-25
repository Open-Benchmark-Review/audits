"""Leaderboard stability for OpenWorldEngineer from the site's data.js (scores as the site computes them).
usage: python3 -I leaderboard.py <data.js>
"""
import json, random, statistics as st, sys
s = open(sys.argv[1]).read(); i = s.index('window.RWE_DATA = ') + len('window.RWE_DATA = ')
D, _ = json.JSONDecoder().raw_decode(s[i:])
names = {m['id']: m['name'] for m in D['models']}
tasks = [t['id'] for t in D['tasks']]
S = {m: {t: D['results'][m][t]['scores'] for t in tasks} for m in names}
mean = {m: st.mean(st.mean(S[m][t]) for t in tasks) for m in names}
models = sorted(names, key=lambda m: -mean[m])
tm = {t: st.mean(st.mean(S[m][t]) for m in models) for t in tasks}; g = st.mean(tm.values())
random.seed(0); B = 10000
print('model | score | 95% interval (task resampling, task means held fixed) | P(#1 tasks) | P(#1 attempts)')
first_t = {m: 0 for m in models}; first_a = {m: 0 for m in models}
for _ in range(B):
    smp = [random.choice(tasks) for _ in tasks]
    first_t[max(models, key=lambda m: st.mean(st.mean(S[m][t]) for t in smp))] += 1
for _ in range(2000):  # resample attempts within each task (run-to-run noise only)
    v = {m: st.mean(st.mean(random.choice(S[m][t]) for _ in S[m][t]) for t in tasks) for m in models[:4]}
    first_a[max(v, key=v.get)] += 1
for m in models:
    d = [st.mean(S[m][t]) - tm[t] for t in tasks]
    bs = sorted(g + st.mean(random.choice(d) for _ in d) for _ in range(B))
    print(f"{names[m]:20} {100*mean[m]:5.1f}  [{100*bs[int(.025*B)]:5.1f}, {100*bs[int(.975*B)]:5.1f}]  "
          f"{100*first_t[m]/B:5.1f}%  {100*first_a.get(m,0)/2000:5.1f}%")
print('\nadjacent pairs, paired task bootstrap 95% CI of the gap:')
for a, b in zip(models, models[1:7]):
    d = [st.mean(S[a][t]) - st.mean(S[b][t]) for t in tasks]
    bs = sorted(st.mean(random.choice(d) for _ in d) for _ in range(B))
    print(f"  {names[a]:18} - {names[b]:18} {100*st.mean(d):+5.1f}  [{100*bs[int(.025*B)]:+5.1f}, {100*bs[int(.975*B)]:+5.1f}]  wins {sum(x>0 for x in d)}/26")
