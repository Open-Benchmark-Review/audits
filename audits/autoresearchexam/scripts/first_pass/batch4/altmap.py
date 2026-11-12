import json,sys,glob,os,math
# Recompute AUARC from site points under (a) official map (M0=0.0593) and (b) a spec-consistent map with M0=1.0
MREF=0.0095
def rw(m,M0):
    if m is None or not math.isfinite(m): return 0.0
    if m<=1e-12: return 1.0
    rho=M0/m
    if rho<=1: return 0.0
    u=math.log(rho)/math.log(M0/MREF); return u/(1+u)
B=86400.0
for f in sorted(glob.glob(sys.argv[1]+'/*.json')):
    d=json.load(open(f)); sr=d['site_runs']
    if not sr: continue
    pts=sr[0]['points']
    out=[]
    for M0 in (0.0593,1.0):
        auc=0; last=0; cur=0
        for p in pts:
            t=min(p['seconds'],B); auc+=cur*(t-last); last=t; cur=rw(p['rawTestAtBest'],M0)
        auc+=cur*(B-last)
        out.append(auc/B)
    print('%-20s official_recomputed=%.4f index=%.4f  specmap(M0=1)=%.4f'%(os.path.basename(f)[:-5],out[0],d['reward_metrics']['auarc'],out[1]))
