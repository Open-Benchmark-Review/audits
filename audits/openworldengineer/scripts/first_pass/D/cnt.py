import gzip,json,sys,re
rx=re.compile(sys.argv[1],re.I)
for f in sys.argv[2:]:
    d=json.load(gzip.open(f))
    n=0;steps=[]
    for s in d['steps']:
        b=json.dumps(s.get('c') or [])
        if rx.search(b): n+=1; steps.append(s['n'])
    print(f.split('/')[-1], round(d['reward'] or 0,3), n, steps[:12])
