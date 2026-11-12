import numpy as np, sys, glob, os
task=sys.argv[1]
dev=sorted(glob.glob(os.path.join(task,'environment/app/data/dev/*.npz')))
def rows(X): return {r.tobytes() for r in np.round(X,8)}
devY={}; devpop=set(); devT=set()
for p in dev:
    d=np.load(p,allow_pickle=False)
    devY[np.round(d['y_train'],6).tobytes()]=p
    devpop|=rows(d['X_train'])|rows(d['X_test'])
    devT|=rows(d['X_train'][d['t_train']==1])
print('dev files',len(dev),'dev population',len(devpop),'treated rows',len(devT))
for split in ['intermediate','final']:
    f=np.load(os.path.join(task,'environment/are-grader-ctx/hidden_data',split,'panel.npz'),allow_pickle=False)
    n=int(f['n_realizations']); dup=0; newrows=0; tausd=[]; ytrain=set()
    for k in range(n):
        y=np.round(f['y_train_%03d'%k],6).tobytes()
        if y in devY: dup+=1
        ytrain.add(y)
        r=rows(f['X_train_%03d'%k])|rows(f['X_test_%03d'%k])
        newrows+=len(r-devpop)
        tausd.append(np.std(f['tau_test_%03d'%k]))
    print(split,'n',n,'y_train identical to a dev file',dup,'rows not in dev pop',newrows,'distinct',len(ytrain))
    globals()[split]=f
# overlap between intermediate and final
iy={np.round(intermediate['y_train_%03d'%k],6).tobytes() for k in range(int(intermediate['n_realizations']))}
fy={np.round(final['y_train_%03d'%k],6).tobytes() for k in range(int(final['n_realizations']))}
print('intermediate/final shared y_train datasets', len(iy&fy))
