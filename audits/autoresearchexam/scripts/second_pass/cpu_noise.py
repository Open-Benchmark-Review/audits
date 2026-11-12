import json,re,sys,random,math
web=sys.argv[1]; runs=sys.argv[2]
s=open(web+'/site-data.js').read(); site,_=json.JSONDecoder().raw_decode(s[s.index('{'):])
names=[t['name'] for t in site['tasks']]; ti=[i for i,n in enumerate(names) if 'CPU LLM' in n][0]
def live(f,var):
    s=open(web+'/'+f).read(); m=re.search('const '+var+'=',s); d,_=json.JSONDecoder().raw_decode(s[m.end():]); return [(p['seconds'],p['value']) for p in d['runs'][ti]['points']]
curves={'argon':live('argon-live-data.js','ARGON_LIVE'),'opus-5-5':live('live-leaderboard.js','OPUS_LIVE')}
for nm in ('claude-fable-5-1','grok-4-6','claude-opus-5'):
    d=json.load(open(runs+'/'+nm+'.json')); curves[nm]=[(p['seconds'],p['testAtBest']) for p in d['site_runs'][0]['points']]
B=86400.
def auc(pts):
    a=0;last=0;cur=0
    for t,v in pts:
        t=min(t,B); a+=cur*(t-last); last=t; cur=v
    return (a+cur*(B-last))/B
toS=lambda r:1+17*r/(1-r); toR=lambda S:(lambda u:u/(1+u))(max(0,(S-1)/17))
base={k:auc(v) for k,v in curves.items()}; print({k:round(v,4) for k,v in base.items()})
for sig in (0.03,0.042,0.059):
    wins={k:0 for k in curves}; N=20000; rnd=random.Random(1)
    for _ in range(N):
        res={}
        for k,pts in curves.items():
            out=[];prev=None;cur=None
            for t,v in pts:
                if v!=prev:  # new pick -> new noise draw
                    cur=toR(toS(v)*math.exp(rnd.gauss(0,sig))) if v>0 else 0.0; prev=v
                out.append((t,cur))
            res[k]=auc(out)
        wins[max(res,key=res.get)]+=1
    print('sigma_log %.3f winner freq'%sig,{k:round(v/N,3) for k,v in wins.items()})
