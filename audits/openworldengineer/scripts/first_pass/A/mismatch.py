import gzip, json, sys, re
OWE = sys.argv[1]
idx = json.load(open(f'{OWE}/site/index.json'))
src = open(f'{OWE}/site/data.js').read()
data = json.loads(src[src.index('{'):src.rstrip().rstrip(';').rindex('}')+1])
tasks = sys.argv[2:] or list(idx['tasks'])
n = 0
for t in tasks:
    for tr in idx['tasks'][t]['trials']:
        d = json.load(gzip.open(f"{OWE}/traj/{tr['file']}"))
        a, b = tr['reward'], d.get('reward')
        res = data['results'].get(tr['model'], {}).get(t, {})
        raw = res.get('raw')
        rawv = raw[tr['attempt']-1] if isinstance(raw, list) and len(raw) >= tr['attempt'] else None
        if (a is None) != (b is None) or (a is not None and abs(a-b) > 1e-9) or (rawv is not None and a is not None and abs(rawv-a) > 6e-5):
            n += 1
            print(t, tr['model'], tr['attempt'], 'index', a, 'trace', b, 'site_raw', rawv, 'metric', d.get('metric'), 'ended', tr['ended_by'], 'regraded', tr['regraded'])
print('mismatches', n)
