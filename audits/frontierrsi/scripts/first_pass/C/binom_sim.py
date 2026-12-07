# Resample each trial's held-out success as Binomial(n, p_hat=raw) and recompute the 90%-of-best reward.
import json,random,sys
F='<FRSI>'
s=open(F+'/site/data.js').read(); d=json.loads(s[s.index('{'):s.rindex('}')+1])
def rew(x,best): return max(0.0,min(1.0,(x-0.9*best)/(0.1*best))) if best>0 else 0
random.seed(0)
for tid,n in [('bfcl-harness',24),('swe-bench-harness',12),('swe-bench-harness',24),('webarena-verified-harness',24)]:
    t=[x for x in d['tasks'] if x['id']==tid][0]
    trials=[(m['model'],i,tr['raw']) for m in t['models'] for i,tr in enumerate(t['trials'] if False else m['trials']) if tr['raw'] is not None]
    N=20000; win={}; avg={m['model']:0 for m in t['models']}; winner_task={}
    for _ in range(N):
        xs=[(mm,i,sum(random.random()<p for _ in range(n))/n) for mm,i,p in trials]
        best=max(x for _,_,x in xs)
        top=[mm for mm,_,x in xs if x==best]
        sc={}
        for mm,i,x in xs: sc[mm]=sc.get(mm,0)+rew(x,best)/2
        for mm in sc: avg[mm]+=sc[mm]/N
        wm=max(sc.values()); ws=[mm for mm in sc if sc[mm]==wm]
        for mm in ws: winner_task[mm]=winner_task.get(mm,0)+1/len(ws)/N
    print('==',tid,'n=',n)
    obs={m['model']:m['avg'] for m in t['models']}
    for mm in sorted(avg,key=lambda k:-avg[k]): print(f'   {mm:20s} observed avg {obs[mm]:.3f}  E[avg] {avg[mm]:.3f}  P(task-winner) {winner_task.get(mm,0):.3f}')
