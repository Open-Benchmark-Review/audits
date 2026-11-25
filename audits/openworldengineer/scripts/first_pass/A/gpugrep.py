import gzip, json, sys, re, glob
OWE = sys.argv[1]; rx = re.compile(sys.argv[2], re.I); tasks = sys.argv[3:]
for t in tasks:
    for f in sorted(glob.glob(f'{OWE}/traj/{t}/*.json.gz')):
        d = json.load(gzip.open(f))
        for s in d['steps']:
            for c in s.get('c') or []:
                a = json.dumps(c.get('a'))
                m = rx.search(a)
                if m:
                    print(t, d['model'], d['attempt'], round(d.get('reward') or 0, 3), f"[{s['n']}]", a[max(0, m.start()-80):m.end()+80].replace('\\n', ' ')[:240], '->', str(c.get('o', ''))[:120].replace('\n', ' '))
