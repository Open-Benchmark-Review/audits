# Multiplicative Gaussian noise on each trial's raw; recompute anchor (best trial) and 90%-rule rewards; model avg winner.
import json,random
F='<FRSI>'
s=open(F+'/site/data.js').read(); d=json.loads(s[s.index('{'):s.rindex('}')+1])
random.seed(1)
for tid in ['cache-aware-replica-routing','adaptive-prefill-chunking','branch-sharing-generation']:
    t=[x for x in d['tasks'] if x['id']==tid][0]; mx=t['direction']=='maximize'
    def rew(x,b): 
        if x is None: return 0
        r=(x-0.9*b)/(0.1*b) if mx else (b/0.9-x)/(b/0.9-b)
        return max(0,min(1,r))
    obs={m['model']:m['avg'] for m in t['models']}
    print('==',tid,'observed winner',max(obs,key=obs.get))
    for sig in (0.005,0.01,0.02):
        N=20000; win={}; ea={k:0 for k in obs}
        for _ in range(N):
            xs={m['model']:[None if tr['raw'] is None else tr['raw']*(1+random.gauss(0,sig)) for tr in m['trials']] for m in t['models']}
            vals=[v for l in xs.values() for v in l if v is not None]
            b=max(vals) if mx else min(vals)
            sc={k:sum(rew(v,b) for v in l)/2 for k,l in xs.items()}
            w=max(sc,key=sc.get); win[w]=win.get(w,0)+1/N
            for k in sc: ea[k]+=sc[k]/N
        print(f'  sigma {sig}: P(winner)', {k:round(v,3) for k,v in sorted(win.items(),key=lambda z:-z[1])[:4]})
        print('     E[avg]', {k:round(ea[k],3) for k in sorted(ea,key=lambda z:-ea[z])[:6]})
