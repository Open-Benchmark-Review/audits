import gzip,json,sys,re,glob
rx=re.compile(sys.argv[1],re.I); k=int(sys.argv[2]); lim=int(sys.argv[3])
n=0
for f in sorted(glob.glob(sys.argv[4])):
    d=json.load(gzip.open(f))
    for s in d['steps']:
        for fld in ('m','r'):
            t=s.get(fld) or ''
            m=rx.search(t)
            if m:
                print(f.split('/')[-1],s['n'],fld,'|',t[max(0,m.start()-k):m.end()+k].replace('\n',' ')); n+=1; break
        if n>=lim: sys.exit()
