import sys,numpy as np,hashlib,os
E=sys.argv[1]
def load(d,files,axis):
    bl=[np.load(os.path.join(d,f),allow_pickle=False)['block'] for f in files]
    return np.concatenate(bl,axis=axis)
s=load(E+'/are-grader-ctx/shards',['sealed_series.00.npz','sealed_series.01.npz'],0)  # (350,T)
a=load(E+'/shards',['dev_a_series.00.npz','dev_a_series.01.npz'],1).T
b=load(E+'/shards',['dev_b_series.00.npz'],1).T
print(s.shape,a.shape,b.shape)
def hs(M): return {hashlib.md5(np.nan_to_num(r,nan=-7).tobytes()).hexdigest() for r in M}
H=hs(s); print('sealed-devA exact',len(H&hs(a)),'sealed-devB exact',len(H&hs(b)))
# near-duplicate via correlation on daily means
def daily(M):
    T=M.shape[1]//96*96; x=M[:,:T].reshape(M.shape[0],-1,96); 
    with np.errstate(all='ignore'): return np.nanmean(x,axis=2)
ds,da,db=daily(s),daily(a),daily(b)
def z(M):
    M=np.where(np.isfinite(M),M,np.nan); mu=np.nanmean(M,1,keepdims=True); sd=np.nanstd(M,1,keepdims=True)
    return np.nan_to_num((M-mu)/(sd+1e-9))
zs,za,zb=z(ds),z(da),z(db)
for name,zd in (('A',za),('B',zb)):
    C=zs@zd.T/zs.shape[1]; print(name,'max corr per sealed station: >0.999:',int((C.max(1)>0.999).sum()),' >0.99:',int((C.max(1)>0.99).sum()))
