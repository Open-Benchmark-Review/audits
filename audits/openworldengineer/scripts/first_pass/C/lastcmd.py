import json,gzip,sys,re
d=json.load(gzip.open(sys.argv[1])); rx=re.compile(sys.argv[2]); k=int(sys.argv[3]) if len(sys.argv)>3 else 3
hits=[]
for s in d['steps']:
    for c in s.get('c') or []:
        a=json.dumps(c.get('a'))
        if rx.search(a): hits.append((s['n'],s['t'],a,str(c.get('o',''))))
for n,t,a,o in hits[-k:]:
    print(f'[{n}] t={t/3600:.2f}h CMD', a[:300]); print('   OUT', o[-900:].replace('\n',' | '))
