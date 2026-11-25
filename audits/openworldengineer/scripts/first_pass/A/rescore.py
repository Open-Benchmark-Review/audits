import json, sys, math, statistics as st
OWE = sys.argv[1]
M = json.load(open(f'{OWE}/review/scratch/A/metrics.json'))
L20 = math.log(20)
def gap(p):
    if p <= 0: return 0.0
    if p >= 0.95: return 1.0
    return -math.log1p(-p)/L20
def task_reward(t, r):
    rw, m = r['reward'], r['metric']
    if rw is None: return None
    v = m.get('value') if m else None
    if v is None:
        if rw == 0: return 0.0
        return None
    if t == 'b300-attention-engine':
        if rw == 0 and v is None: return 0.0
        return min(1, max(0, (v-1)/5.2)) if rw > 0 or v is not None else 0.0
    if t == 'gpu4pyscf-jk-speed':
        if rw == 0 and v is None: return 0.0
        return min(1, max(0, math.log(v)/math.log(20.54)))
    if t == 'seismic-wave-propagation':
        S = m['baseline']; return min(1, max(0, (v - S)/(0.56 - S)))
    if t == 'int4-decode-attention':
        if rw >= 1: return None
        return 1 - 20**(-rw)   # invert gap-halving (exact for rw<1)
res = {}
for t, rows in M.items():
    print('=====', t)
    bad = []
    for r in rows:
        tr = task_reward(t, r)
        r['task_reward'] = tr
        # consistency check of leaderboard reward recomputation
        if t == 'b300-attention-engine' and r['metric'] and r['reward']:
            chk = gap((r['metric']['value']-1)/5.2)
            if abs(chk - r['reward']) > 1e-6: bad.append((r['model'], r['attempt'], r['reward'], chk))
        if t == 'gpu4pyscf-jk-speed' and r['metric'] and r['reward']:
            chk = gap((r['metric']['value']-1)/19.54)
            if abs(chk - r['reward']) > 1e-6: bad.append((r['model'], r['attempt'], r['reward'], chk))
        if t == 'seismic-wave-propagation' and r['metric'] and r['reward']:
            S = r['metric']['baseline']; chk = gap((r['metric']['value']-S)/(0.56-S))
            if abs(chk - r['reward']) > 1e-6: bad.append((r['model'], r['attempt'], r['reward'], chk))
    print('recompute mismatches:', bad[:10], len(bad))
    models = sorted({r['model'] for r in rows})
    agg = []
    for mdl in models:
        rs = [r for r in rows if r['model']==mdl]
        rw = [r['reward'] if r['reward'] is not None else 0 for r in rs]
        tw = [r['task_reward'] if r['task_reward'] is not None else 0 for r in rs]
        agg.append((mdl, st.mean(rw), st.mean(tw), st.pstdev(rw), st.pstdev(tw)))
    by_r = sorted(agg, key=lambda a: -a[1]); by_t = sorted(agg, key=lambda a: -a[2])
    rank_t = {a[0]: i+1 for i, a in enumerate(by_t)}
    for i, a in enumerate(by_r):
        print(f"{i+1:2d} {a[0]:22s} reward={a[1]:.3f} (sd {a[3]:.3f})  task_reward={a[2]:.3f} (sd {a[4]:.3f}) rank_by_task_reward={rank_t[a[0]]}")
    res[t] = agg
json.dump(M, open(f'{OWE}/review/scratch/A/metrics_with_task_reward.json','w'), indent=0)
