import gzip, json, sys, math, os
OWE = sys.argv[1]
tasks = sys.argv[2:]
idx = json.load(open(f'{OWE}/site/index.json'))
out = {}
for t in tasks:
    rows = []
    for tr in idx['tasks'][t]['trials']:
        d = json.load(gzip.open(f"{OWE}/traj/{tr['file']}"))
        rows.append(dict(model=tr['model'], attempt=tr['attempt'], reward=tr['reward'], ended_by=tr['ended_by'],
                         regraded=tr['regraded'], metric=d.get('metric'), agent_sec=d.get('agent_sec'),
                         nsub=len(d.get('submissions') or []), graded=d.get('graded'), ungraded=d.get('ungraded')))
    out[t] = rows
json.dump(out, open(f'{OWE}/review/scratch/A/metrics.json', 'w'), indent=0)
for t in tasks:
    print('==', t)
    for r in out[t][:3]: print(r)
