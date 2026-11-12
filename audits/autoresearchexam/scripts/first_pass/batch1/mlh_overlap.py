import sys,numpy as np,hashlib
t=sys.argv[1]+'/environment/are-grader-ctx/hidden_data/'
a=sys.argv[1]+'/environment/app/data/'
def rows(A): return [hashlib.md5(np.ascontiguousarray(r).tobytes()).hexdigest() for r in A]
qi=np.load(t+'intermediate/query_features.npy'); qf=np.load(t+'final/query_features.npy')
tr=np.load(a+'train_features.npy'); trh=np.load(t+'train/train_features.npy')
db=np.concatenate([np.load(t+f'database/db_features_{i}.npy') for i in range(3)])
print('shapes qi',qi.shape,'qf',qf.shape,'tr',tr.shape,'db',db.shape)
print('agent train == hidden train', np.array_equal(tr,trh))
Rqi,Rqf,Rtr,Rdb=map(lambda A:set(rows(A)),(qi,qf,tr,db))
print('qi&qf',len(Rqi&Rqf),'qi&db',len(Rqi&Rdb),'qf&db',len(Rqf&Rdb),'tr&db',len(Rtr&Rdb),'tr&qi',len(Rtr&Rqi),'tr&qf',len(Rtr&Rqf))
dbr=rows(db); idx=[i for i,h in enumerate(dbr) if h in Rtr]; print('train rows positions in db: min',min(idx),'max',max(idx),'count',len(idx))
