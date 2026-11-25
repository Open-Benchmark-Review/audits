import json,gzip,math,glob,sys,collections,random,statistics as st
OWE=sys.argv[1]; T='gpu4pyscf-jk-speed'
idx={(x['model'],x['attempt']):x for x in json.load(open(f'{OWE}/site/index.json'))['tasks'][T]['trials']}
GF=20.54; LN20=math.log(20)
def rw(g):
    p=(g-1)/(GF-1)
    if p<=0: return 0.0
    if p>=0.95: return 1.0
    return -math.log1p(-p)/LN20
def tr(g): return min(1,max(0,math.log(g)/math.log(GF)))
rows=[];bad=0;nog=0
for f in sorted(glob.glob(f'{OWE}/traj/{T}/*.json.gz')):
    d=json.load(gzip.open(f)); m=d['metric'] or {}; g=m.get('value'); r=d['reward'] or 0.0
    if g is None or r==0: a,b=0.0,0.0; nog+= (g is None)
    else: a,b=rw(g),tr(g)
    if abs(a-r)>1e-4: bad+=1; print('mismatch',f,r,a,g)
    rows.append(dict(model=d['model'],att=d['attempt'],g=g,reward=r,task_reward=b,ended=d['ended_by']))
print('mismatches',bad,'no metric',nog)
by=collections.defaultdict(list)
for x in rows: by[x['model']].append(x)
A={m:st.mean(x['reward'] for x in v) for m,v in by.items()}
B={m:st.mean(x['task_reward'] for x in v) for m,v in by.items()}
ra=sorted(A,key=lambda m:-A[m]); rb=sorted(B,key=lambda m:-B[m])
for i,m in enumerate(ra):
    gs=sorted(round(x['g'],2) if x['g'] and x['reward']>0 else 0 for x in by[m])
    print(f"{m:22} reward {A[m]:.4f} ({i+1}) task_reward {B[m]:.4f} ({rb.index(m)+1}) G={gs}")
random.seed(1)
for key in ('reward','task_reward'):
    w=collections.Counter(); pair=collections.Counter()
    for _ in range(10000):
        s={m:st.mean(random.choice(v)[key] for _ in v) for m,v in by.items()}
        w[max(s,key=s.get)]+=1
    print(key,[(m,c/10000) for m,c in w.most_common(3)])
# per-attempt order preserved?
pos=[x for x in rows if x['reward']>0]
viol=sum(1 for a in pos for b in pos if a['reward']<b['reward'] and a['task_reward']>b['task_reward']+1e-12)
print('per-attempt order violations',viol)
# spearman-ish: pairs of models whose order flips, with gaps
flips=[(m1,m2,A[m1]-A[m2],B[m1]-B[m2]) for m1 in A for m2 in A if A[m1]>A[m2] and B[m1]<B[m2]]
for f in flips: print('flip',f)
