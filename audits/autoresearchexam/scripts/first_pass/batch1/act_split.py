import sys,numpy as np,glob,os,hashlib
R=sys.argv[1]
def info(p):
    z=np.load(p,allow_pickle=False)
    pan=z['panel']; em=z['eval_mask']; 
    obs=~np.isnan(pan)
    return pan, em, z['eval_true'], int(z['seed'])
sets={}
for sp,d in [('dev','environment/app/data/dev'),('int','environment/are-grader-ctx/hidden_data/intermediate'),('fin','environment/are-grader-ctx/hidden_data/final')]:
    rows=set(); out=[]
    for f in sorted(glob.glob(os.path.join(R,d,'*.npz'))):
        pan,em,et,seed=info(f)
        obsfrac=np.mean(~np.isnan(pan)); 
        out.append((os.path.basename(f),pan.shape[1],round(obsfrac,3),int(em.sum()),seed))
        # firm-level series hash (full 60x45 with nan->0 plus mask) 
        for i in range(pan.shape[1]):
            v=pan[:,i,:]
            rows.add(hashlib.md5(np.nan_to_num(v,nan=9).tobytes()).hexdigest())
    sets[sp]=rows
    print(sp,out)
print('overlap dev-int',len(sets['dev']&sets['int']),'dev-fin',len(sets['dev']&sets['fin']),'int-fin',len(sets['int']&sets['fin']))
