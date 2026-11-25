"""Per-task score table from the site index and data.js.
usage: python3 -I task_table.py <index.json> <data.js> <task>
"""
import json, sys, statistics as st
idx = json.load(open(sys.argv[1])); task = sys.argv[3]
s = open(sys.argv[2]).read(); i = s.index('window.RWE_DATA = ') + len('window.RWE_DATA = ')
D, _ = json.JSONDecoder().raw_decode(s[i:])
rows = {}
for x in idx['tasks'][task]['trials']:
    rows.setdefault(x['model'], []).append(x)
out = []
for m, xs in rows.items():
    r = [x['reward'] for x in xs]
    rr = [v for v in r if v is not None]
    sc = D['results'][m][task]['scores']
    out.append((st.mean(sc), m, rr, xs))
for mean_sc, m, rr, xs in sorted(out, reverse=True):
    ends = ','.join(sorted({x['ended_by'] for x in xs if x['ended_by'] != 'submit'}))
    reg = sum(x['regraded'] for x in xs)
    print(f"{m:22} site_score={mean_sc:.3f} raw: mean={st.mean(rr):.3f} min={min(rr):.3f} max={max(rr):.3f} "
          f"zeros={sum(v == 0 for v in rr)} regraded={reg} non_submit={ends or '-'}")
    print('      ', ' '.join(f"a{x['attempt']}={x['reward'] if x['reward'] is None else round(x['reward'],3)}" for x in sorted(xs, key=lambda x: x['attempt'])))
