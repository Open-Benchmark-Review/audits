import json,sys,glob,os,math,re
MREF=0.0095;B=86400.0
def rw(m,M0):
    if m is None or not math.isfinite(m): return 0.0
    if m<=1e-12: return 1.0
    rho=M0/m
    if rho<=1: return 0.0
    u=math.log(rho)/math.log(M0/MREF); return u/(1+u)
def auc(pts,f):
    a=0;last=0;cur=0
    for p in pts:
        t=min(p['seconds'],B); a+=cur*(t-last); last=t; cur=f(p)
    return (a+cur*(B-last))/B
rows=[]
for f in sorted(glob.glob(sys.argv[1]+'/*.json')):
    d=json.load(open(f)); sr=d['site_runs']; nm=os.path.basename(f)[:-5]
    bv=d['reward_metrics']['bestValidationScore']; idx=d['reward_metrics']['auarc']; ft=d['index_metrics'].get('score')
    if not sr: rows.append((nm,idx,None,None,None,bv,ft));continue
    pts=sr[0]['points']
    a0=auc(pts,lambda p:rw(p['rawTestAtBest'],0.0593)); a1=auc(pts,lambda p:rw(p['rawTestAtBest'],1.0))
    # alternative: M0=1/6-ish? anchor at metric of one failing setting with otherwise ref-quality
    a2=auc(pts,lambda p:rw(p['rawTestAtBest'],0.2))
    rows.append((nm,idx,a0,a1,a2,bv,ft))
    # flip info
    z=[p for p in pts if p['testAtBest']==0]
    if z: print(nm,'first test0 at %.1fh rawtest %.4f'%(z[0]['seconds']/3600,z[0]['rawTestAtBest']),'final raw %.4f'%pts[-1]['rawTestAtBest'], 'prev rawval %.6f -> %.6f'%(pts[pts.index(z[0])-1]['rawValidation'],z[0]['rawValidation']))
print('%-18s %7s %7s %7s %7s %7s %7s'%('run','index','offic','M0=1','M0=.2','bestval','final'))
for r in sorted(rows,key=lambda r:-r[1]):
    print('%-18s '%r[0]+' '.join('%7.4f'%x if x is not None else '   -   ' for x in r[1:]))
# spearman best val vs final test
def rank(x):
    s=sorted(range(len(x)),key=lambda i:x[i]); r=[0]*len(x); i=0
    while i<len(s):
        j=i
        while j+1<len(s) and x[s[j+1]]==x[s[i]]: j+=1
        for q in range(i,j+1): r[s[q]]=(i+j)/2
        i=j+1
    return r
bv=[r[5] for r in rows]; ft=[r[6] for r in rows]
rb,rf=rank(bv),rank(ft); n=len(rb); mb=sum(rb)/n; mf=sum(rf)/n
num=sum((a-mb)*(b-mf) for a,b in zip(rb,rf)); den=math.sqrt(sum((a-mb)**2 for a in rb)*sum((b-mf)**2 for b in rf))
print('spearman bestval vs final test', num/den, 'n',n, 'final test zero', sum(1 for x in ft if x==0))
