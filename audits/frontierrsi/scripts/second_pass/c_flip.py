import json
F='<FRSI>'
s=open(F+'/site/data.js').read(); d=json.loads(s[s.index('{'):s.rindex('}')+1])
def rew(raw,best):
    return max(0.0,min(1.0,(raw-0.9*best)/(0.1*best)))
for t in d['tasks']:
    if t['id'] not in ('bfcl-harness','swe-bench-harness','webarena-verified-harness'): continue
    n=12 if t['id']=='swe-bench-harness' else 24
    tr=[(m['model'],i,round(x['raw']*n)) for m in t['models'] for i,x in enumerate(m['trials'])]
    def winner(counts):
        best=max(counts.values())/n
        av={}
        for (mm,i),k in counts.items(): av[mm]=av.get(mm,0)+rew(k/n,best)/2
        top=max(av.values()); w=[m for m,v in av.items() if abs(v-top)<1e-9]
        return w,av
    base={(m,i):k for m,i,k in tr}
    w0,av0=winner(base)
    res={'same':0,'tie':0,'change':0}; ch=[]
    for key in base:
        for dlt in (-1,1):
            c=dict(base); c[key]=max(0,min(n,c[key]+dlt))
            w,av=winner(c)
            if w==w0: res['same']+=1
            elif w0[0] in w: res['tie']+=1
            else: res['change']+=1; ch.append((key,dlt,w))
    print(t['id'],'winner',w0,res,ch[:6])
