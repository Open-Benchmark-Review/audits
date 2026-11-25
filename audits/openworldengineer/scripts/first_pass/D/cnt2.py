import gzip,json,sys,re,glob
rx=re.compile(sys.argv[1],re.I)
for f in sorted(glob.glob(sys.argv[2])):
    d=json.load(gzip.open(f)); n=0; st=[]
    for s in d['steps']:
        b=json.dumps({k:s.get(k) for k in ('m','r','c')})
        if rx.search(b): n+=1; st.append(s['n'])
    subs=d.get('submissions') or []
    last=' | '.join(x['desc'][:70] for x in subs[-2:])
    print(f"{f.split('/')[-1][:-8]:24} r={round(d['reward'] or 0,3):<6} hits={n:<3} last={st[-3:]} :: {last[:150]}")
