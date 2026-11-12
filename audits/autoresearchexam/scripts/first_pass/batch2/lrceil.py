import sys,numpy as np,gzip,json,re
H=sys.argv[1]
def fit(X,y,C=1.0,it=50):
    n,d=X.shape; Xb=np.hstack([X,np.ones((n,1))]); w=np.zeros(d+1)
    reg=np.ones(d+1)/C; reg[-1]=0
    for _ in range(it):
        p=1/(1+np.exp(-Xb@w)); g=Xb.T@(p-y)+reg*w
        Hs=(Xb*(p*(1-p))[:,None]).T@Xb+np.diag(reg)+1e-9*np.eye(d+1)
        w-=np.linalg.solve(Hs,g)
    return w
def f1m(y,p):
    out=[]
    for c in (0,1):
        tp=((p==c)&(y==c)).sum(); fp=((p==c)&(y!=c)).sum(); fn=((p!=c)&(y==c)).sum()
        out.append(2*tp/(2*tp+fp+fn))
    return 100*np.mean(out)
for draw in ('s0','s1'):
    X=np.load(f'{H}/pools/pool_{draw}_X.npy').astype(float); y=np.load(f'{H}/pools/pool_{draw}_y.npy').astype(float)
    texts=[json.loads(l)['text'] for l in gzip.open(f'{H}/pools/pool_{draw}.jsonl.gz','rt')]
    rev=np.array(['<br' in t or len(t)>600 for t in texts])
    for name,m in (('all',np.ones(len(y),bool)),('reviewish',rev)):
        w=fit(X[m],y[m])
        for ph in ('intermediate','final'):
            E=np.load(f'{H}/{ph}/eval_{draw}_X.npy').astype(float); ey=np.load(f'{H}/{ph}/eval_y.npy')
            p=(np.hstack([E,np.ones((len(E),1))])@w>0).astype(int)
            print(draw,name,m.sum(),ph,round(f1m(ey,p),2))
