import gzip,json,sys,glob,re
OWE='<OWE>'
task=sys.argv[1]; rx=re.compile(sys.argv[2],re.I)
for f in sorted(glob.glob(f'{OWE}/traj/{task}/*.json.gz')):
    d=json.load(gzip.open(f))
    for s in d['steps']:
        for c in s.get('c') or []:
            if c['f'] in ('web_fetch','web_search'):
                a=json.dumps(c.get('a'))
                if rx.search(a): print(d['model'],d['attempt'],d['reward'],s['n'],c['f'],a[:200],'->',str(c.get('o',''))[:160].replace('\n',' '))
