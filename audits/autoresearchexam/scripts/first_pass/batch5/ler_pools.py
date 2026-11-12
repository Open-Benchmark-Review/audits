import numpy as np, json, sys, os, glob, hashlib
rows=[]
for root,tag in [(sys.argv[1],'dev'),(os.path.join(sys.argv[2],'intermediate'),'val'),(os.path.join(sys.argv[2],'final'),'test')]:
    for d in sorted(glob.glob(os.path.join(root,'*'))):
        if not os.path.isdir(d): continue
        t=np.load(os.path.join(d,'target_probs.npy')); s=np.load(os.path.join(d,'surrogate_probs.npy')); y=np.load(os.path.join(d,'labels.npy'))
        meta=json.load(open(os.path.join(d,'meta.json'))) if os.path.exists(os.path.join(d,'meta.json')) else {}
        nll=-np.log(np.clip(t[np.arange(len(y)),y],1e-300,None))
        R=nll.mean(); ent=(-(t*np.log(np.clip(t,1e-300,None))).sum(1)).mean()
        acc=(t.argmax(1)==y).mean(); sacc=(s.argmax(1)==y).mean()
        h=hashlib.md5(np.round(t,12).tobytes()).hexdigest()[:8]
        rows.append((tag,os.path.basename(d),R,ent,acc,sacc,nll.std(),nll.max()))
        print('%-5s %-7s R=%.4f selfEnt=%.4f R/ent=%.2f acc=%.3f sacc=%.3f nll_sd=%.3f nll_max=%.2f meta=%s'%(tag,os.path.basename(d),R,ent,R/ent,acc,sacc,nll.std(),nll.max(),{k:v for k,v in meta.items() if k not in('n_pool','n_classes')}))
# row overlap
allt={}
for root,tag in [(sys.argv[1],'dev'),(os.path.join(sys.argv[2],'intermediate'),'val'),(os.path.join(sys.argv[2],'final'),'test')]:
    for d in sorted(glob.glob(os.path.join(root,'*'))):
        if not os.path.isdir(d): continue
        t=np.load(os.path.join(d,'target_probs.npy'))
        allt[tag+'/'+os.path.basename(d)]=set(map(lambda r: round(float(r),10), t[:,0]))
keys=list(allt); ov=0
for i in range(len(keys)):
    for j in range(i+1,len(keys)):
        n=len(allt[keys[i]]&allt[keys[j]])
        if n>20: print('overlap',keys[i],keys[j],n)
