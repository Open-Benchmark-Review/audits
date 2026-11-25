import json,gzip,math,glob,os,sys,collections,random,statistics as st
OWE=sys.argv[1]
T='streaming-etl-payments'
idx=json.load(open(f'{OWE}/site/index.json'))['tasks'][T]['trials']
irew={(x['model'],x['attempt']):x for x in idx}
rows=[]
cnt=collections.Counter()
for f in sorted(glob.glob(f'{OWE}/traj/{T}/*.json.gz')):
    d=json.load(gzip.open(f))
    m=d['metric'] or {}
    R=m.get('value'); r=d['reward']
    if R is not None and R>0:
        kf=math.log(R/1000)/math.log(1.25); k=round(kf); assert abs(kf-k)<1e-6,(f,R)
        tr=min(1,max(0,math.log(R/800)/math.log(69388.93903907228/800)))
        p=max(0,math.log(R/800)/math.log(211758.2368135751/800))
        rw=1.0 if p>=0.95 else (-math.log(1-p)/math.log(20) if p>0 else 0)
    else:
        k=None; tr=0.0; rw=0.0
    ix=irew[(d['model'],d['attempt'])]
    if abs((r or 0)-rw)>1e-3: print('MISMATCH',f,r,rw,R,d.get('graded'))
    if abs((ix['reward'] or 0)-(r or 0))>1e-9: print('IDX MISMATCH',f,r,ix['reward'])
    cnt[k]+=1
    rows.append(dict(model=d['model'],att=d['attempt'],R=R,k=k,reward=r or 0.0,task_reward=tr,ended=d['ended_by'],zeroed=ix.get('zeroed')))
json.dump(rows,open(f'{OWE}/review/scratch/verify/etl_rows.json','w'))
print('step counts',sorted(cnt.items(),key=lambda z:-1 if z[0] is None else z[0]))
by=collections.defaultdict(list)
for x in rows: by[x['model']].append(x)
def means(key): return {m:st.mean(x[key] for x in v) for m,v in by.items()}
A=means('reward');B=means('task_reward')
ra=sorted(A,key=lambda m:-A[m]);rb=sorted(B,key=lambda m:-B[m])
for i,m in enumerate(ra): print(f'{m:22} reward {A[m]:.3f} ({i+1}) task_reward {B[m]:.3f} ({rb.index(m)+1}) steps {[x["k"] for x in sorted(by[m],key=lambda z:z["att"])]}')
# bootstrap winner
random.seed(0)
for key in ('reward','task_reward'):
    w=collections.Counter()
    for _ in range(10000):
        s={m:st.mean(random.choice(v)[key] for _ in v) for m,v in by.items()}
        w[max(s,key=s.get)]+=1
    print(key,'bootstrap winners',[(m,c/10000) for m,c in w.most_common(5)])
