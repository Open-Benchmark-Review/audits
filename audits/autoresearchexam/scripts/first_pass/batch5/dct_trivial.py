import pandas as pd, numpy as np, sys, os
rankdata=lambda s: pd.Series(s).rank().to_numpy()
def roc_auc_score(y,s):
    y=np.asarray(y); s=np.asarray(s,float); r=rankdata(s); n1=y.sum(); n0=len(y)-n1
    return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
r=sys.argv[1]
dev=pd.read_csv(os.path.join(r,'shared/dev.csv')); res=pd.read_csv(os.path.join(r,'shared/reservoir.csv'))
ev=pd.read_csv(os.path.join(r,'final/evalpool.csv'))
rng=np.random.default_rng(0)
tr=pd.concat([dev,res.sample(3500,random_state=0)])
F=[f'f{i}' for i in range(9)]
p=tr.y.mean()
for c in F:
    raw=max(roc_auc_score(ev.y,ev[c]),1-roc_auc_score(ev.y,ev[c]))
    freq=pd.concat([tr[c],ev[c]]).value_counts()
    fa=roc_auc_score(ev.y,ev[c].map(freq)); fa=max(fa,1-fa)
    g=tr.groupby(c).y.agg(['sum','count'])
    te=((g['sum']+10*p)/(g['count']+10))
    s=ev[c].map(te).fillna(p)
    print(c,'raw-code AUC %.3f  freq AUC %.3f  TE AUC %.3f'%(raw,fa,roc_auc_score(ev.y,s)))
