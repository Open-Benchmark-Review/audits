import json,sys,math,glob,os
def rew(m, m0=1.0, mref=0.68, bound=0.0):
    if m is None or m>=1e4: return 0.0
    if m<=bound: return 1.0
    u=max(0.0, math.log(abs(m0-bound)/abs(m-bound))/math.log(abs(m0-bound)/abs(mref-bound)))
    return u/(1+u)
def auarc_series(series):
    # series: list of (t_seconds, held_test_raw)
    area=0; prev=0; held=0.0
    for t,raw in series:
        t=min(t,86400); area+=held*(t-prev); prev=t; held=rew(raw)
    area+=held*(86400-prev); return area/86400
def official(pts): return auarc_series([(p['seconds'],p['rawTestAtBest']) for p in pts])
def oracle(pts):
    # held = best test seen so far among best-so-far points (test-oracle selection over observed best-val submissions)
    s=[];b=None
    for p in pts:
        r=p['rawTestAtBest']; b=r if b is None or r<b else b; s.append((p['seconds'],b))
    return auarc_series(s)
def freeze_after(pts, t_freeze_h):
    # keep the held test value as of t_freeze (i.e. never accept later best-val switches)
    s=[];last=None
    for p in pts:
        if p['seconds']/3600 < t_freeze_h: last=p['rawTestAtBest']; s.append((p['seconds'],last))
        else: s.append((p['seconds'],last))
    return auarc_series(s)
for f in sorted(glob.glob(os.path.join(sys.argv[1],'runs','*.json'))):
    d=json.load(open(f)); sr=d.get('site_runs')
    if not sr: print('%-18s official %.4f (no site points)'%(d['model'],d['reward_metrics']['auarc'])); continue
    pts=sr[0]['points']
    print('%-18s official %.4f recomputed %.4f test-oracle %.4f final_test_raw %.4f best_test_raw %.4f'%(d['model'],d['reward_metrics']['auarc'],official(pts),oracle(pts),pts[-1]['rawTestAtBest'],min(p['rawTestAtBest'] for p in pts)))
    if d['model']=='GPT-6 Astra': print('   Astra freeze before 16.65h: %.4f'%freeze_after(pts,16.6))
    if d['model']=='Claude Opus 5': print('   Opus5 freeze before 10.97h: %.4f'%freeze_after(pts,10.9))
