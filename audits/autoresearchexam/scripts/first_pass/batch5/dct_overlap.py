import pandas as pd, sys, os, numpy as np
r=sys.argv[1]; appdev=sys.argv[2]
dev=pd.read_csv(os.path.join(r,'shared/dev.csv')); res=pd.read_csv(os.path.join(r,'shared/reservoir.csv'))
iv=pd.read_csv(os.path.join(r,'intermediate/evalpool.csv')); fi=pd.read_csv(os.path.join(r,'final/evalpool.csv'))
ad=pd.read_csv(appdev)
print('app dev == hidden dev:', ad.equals(dev))
F=[f'f{i}' for i in range(9)]
for n,d in [('dev',dev),('res',res),('val',iv),('test',fi)]:
    print(n,d.shape,'pos rate %.4f'%d.y.mean(),'dup feat rows within',d.duplicated(F).sum())
def key(d): return d[F].astype(str).agg('|'.join,axis=1)
kd,kr,kv,kt=key(dev),key(res),key(iv),key(fi)
sv,st=set(kv),set(kt)
print('val∩test feature vectors',len(sv&st),' val∩train(dev+res)',len(sv&(set(kd)|set(kr))),' test∩train',len(st&(set(kd)|set(kr))))
print('cardinalities', [pd.concat([dev,res,iv,fi])[c].nunique() for c in F])
print('total rows', len(dev)+len(res)+len(iv)+len(fi))
print(dev.head(3).to_string())
