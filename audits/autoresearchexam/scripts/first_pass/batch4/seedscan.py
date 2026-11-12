import numpy as np, sys, os
# usage: seedscan.py <npz> <seed_lo> <seed_hi>
d=np.load(sys.argv[1]); X=d['X'].astype(float); G=d['G'].astype(int); K=1600
lo,hi=int(sys.argv[2]),int(sys.argv[3])
c=np.bincount(G,minlength=K); S=np.zeros((K,X.shape[1])); np.add.at(S,G,X)
ok=c>=15; M=np.zeros_like(S); M[ok]=S[ok]/c[ok,None]
idx=np.where(ok)[0]; Mo=M[idx]; Mo=Mo-Mo.mean(0); tot=(Mo**2).sum()
def F(chunk):
    ch=chunk[idx]; s=0.0
    for j in range(10):
        m=ch==j
        if m.sum(): s+=m.sum()*(Mo[m].mean(0)**2).sum()
    return s/tot   # fraction of centroid variance explained by chunk labels
best=[]
for s in range(lo,hi):
    p=np.random.default_rng(s).permutation(K); ch=np.empty(K,int); ch[p]=np.arange(K)//160
    best.append((F(ch),s))
best.sort(reverse=True)
r=[b[0] for b in best]
print(os.path.basename(sys.argv[1]),'top',[(round(a,3),b) for a,b in best[:3]],'median',round(float(np.median(r)),3))
