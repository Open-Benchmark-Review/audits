import json, gzip, sys, os, glob
task = sys.argv[1]
for f in sorted(glob.glob(f'traj/{task}/*.json.gz')):
    d = json.load(gzip.open(f))
    out = []
    for s in d['steps']:
        for c in s.get('c') or []:
            if c['f'] in ('web_search', 'web_fetch'):
                a = c.get('a') or {}
                q = a.get('query') or a.get('url') or json.dumps(a)
                out.append(f"  [{s['n']}] {c['f']}: {str(q)[:140]!r} -> {len(str(c.get('o','')))}ch {str(c.get('o',''))[:100]!r}")
    if out:
        print(os.path.basename(f), 'reward', d['reward'])
        print('\n'.join(out))
