import json,sys,glob,os
def rank(v):
    o=sorted(range(len(v)),key=lambda k:v[k]); r=[0]*len(v)
    for j,k in enumerate(o): r[k]=j
    return r
def sp(a,b):
    ra,rb=rank(a),rank(b); n=len(a); ma=sum(ra)/n; mb=sum(rb)/n
    c=sum((x-ma)*(y-mb) for x,y in zip(ra,rb)); va=sum((x-ma)**2 for x in ra); vb=sum((y-mb)**2 for y in rb)
    return c/(va*vb)**.5 if va and vb else float('nan')
rows=[]
for f in sorted(glob.glob(sys.argv[1]+'/*.json')):
  d=json.load(open(f)); rm=d['reward_metrics'] or {}
  sr=d['site_runs']; st=sr[0].get('status') if sr else '-'; ex=sr[0].get('extension') if sr else '-'
  rows.append((os.path.basename(f)[:-5],rm.get('auarc'),rm.get('bestValidationScore'),rm.get('score'),st,ex,d['run']))
rows.sort(key=lambda r:-(r[1] or 0))
for r in rows: print('%-28s auarc=%.4f bestVal=%.4f test=%.4f %s ext=%s %s'%r)
P=[r for r in rows if r[6]=='primary']
print('spearman(bestVal,test)=%.2f'%sp([r[2] for r in P],[r[3] for r in P]))
