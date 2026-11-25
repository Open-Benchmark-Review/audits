import gzip,json,sys,re
rx=re.compile(sys.argv[1],re.I); k=int(sys.argv[2])
for f in sys.argv[3:]:
    d=json.load(gzip.open(f)); hits=[]
    for s in d['steps']:
        for c in s.get('c') or []:
            b=json.dumps(c.get('a'))
            for m in rx.finditer(b):
                hits.append((s['n'],b[max(0,m.start()-k):m.end()+k]))
    print('##',f.split('/')[-1],round(d['reward'] or 0,3),len(hits))
    for n,h in hits[-4:]: print('   [%d]'%n,h.replace('\\n',' ')[:2*k+40])
