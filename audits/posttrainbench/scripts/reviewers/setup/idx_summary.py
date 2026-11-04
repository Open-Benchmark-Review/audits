import json,sys,collections
d=json.load(open(sys.argv[1]))
runs=d['runs']
print('build_ts',d.get('build_ts'),'nruns',len(runs))
print('keys',sorted(runs[0].keys()))
c=collections.defaultdict(lambda: collections.Counter())
for r in runs:
    c[r['experiment']][(r.get('judge_version'),r['benchmark'] in ('bfcl','aime2026'))]+=1
for e in sorted(c):
    print(e, dict(c[e]))
