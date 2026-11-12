import json,sys,glob,os
rows=[]
for f in sorted(glob.glob(os.path.join(sys.argv[1],'*.json'))):
    d=json.load(open(f)); rm=d['reward_metrics']; sr=d.get('site_runs')
    sr = sr[0] if isinstance(sr,list) and sr else (sr if isinstance(sr,dict) else {})
    pts=sr.get('points') or []
    first=pts[0]['seconds'] if pts else None
    rows.append((d['model'],d['run'],rm.get('auarc'),rm.get('bestValidationScore'),rm.get('score'),sr.get('status'),sr.get('extension'),first, pts[-1].get('rawValidation') if pts else None, pts[-1].get('rawTestAtBest') if pts else None))
rows.sort(key=lambda r:-(r[2] or 0))
for r in rows: print('|'.join(str(round(x,4)) if isinstance(x,float) else str(x) for x in r))
def rank(v):
    s=sorted(range(len(v)),key=lambda i:v[i]); r=[0]*len(v)
    for k,i in enumerate(s): r[i]=k
    return r
v=[r[3] for r in rows]; t=[r[4] for r in rows]
rv,rt=rank(v),rank(t); n=len(v)
print('spearman val-test', 1-6*sum((a-b)**2 for a,b in zip(rv,rt))/(n*(n*n-1)))
