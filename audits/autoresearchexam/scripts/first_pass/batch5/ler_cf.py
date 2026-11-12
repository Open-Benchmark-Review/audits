import json,sys,math
def rew(m, m0=1.0, mref=0.68, bound=0.0):
    if m>=1e4: return 0.0
    if m<=bound: return 1.0
    u=max(0.0, math.log(abs(m0-bound)/abs(m-bound))/math.log(abs(m0-bound)/abs(mref-bound)))
    return min(1,u/(1+u))
def auarc(pts, skip=()):
    area=0; prev=0; held=0; best=-1e18
    for p in pts:
        t=min(p['seconds'],86400); area+=held*(t-prev); prev=t
        if p['iteration'] in skip: continue
        v=-p['rawValidation']
        if v>best: best=v; held=rew(p['rawTestAtBest'])
    area+=held*(86400-prev); return area/86400
for f in sys.argv[1:]:
    d=json.load(open(f)); s=d['site_runs']; s=s[0] if isinstance(s,list) else s
    pts=s['points']
    # site points already give "best so far" raw; reconstruct per-iteration best-so-far
    print(d['model'],'official',round(d['reward_metrics']['auarc'],4),'recomputed',round(auarc(pts),4))
