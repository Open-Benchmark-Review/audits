import sys,numpy as np
z=np.load(sys.argv[1],allow_pickle=False); p=z['panel']; T,N,K=p.shape
grid=(np.arange(N)+0.5)/N-0.5
on=0; tot=0; dup=0
for t in range(0,T,7):
    for k in range(0,K,5):
        v=p[t,:,k]; v=v[~np.isnan(v)]
        idx=np.rint((v+0.5)*N-0.5).astype(int)
        on+=np.sum(np.abs(grid[np.clip(idx,0,N-1)]-v)<1e-9); tot+=len(v); dup+=len(v)-len(set(idx))
print('N',N,'on-grid frac',on/tot,'dups',dup)
