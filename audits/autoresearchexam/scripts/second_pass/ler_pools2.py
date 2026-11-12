import numpy as np, glob, os, sys
base=sys.argv[1]
for tag,root in [('dev',base+'/environment/app/data/dev'),('val',base+'/environment/are-grader-ctx/hidden_data/intermediate'),('test',base+'/environment/are-grader-ctx/hidden_data/final')]:
    for d in sorted(glob.glob(root+'/*')):
        if not os.path.isdir(d): continue
        t=np.load(d+'/target_probs.npy'); s=np.load(d+'/surrogate_probs.npy'); y=np.load(d+'/labels.npy')
        nll=-np.log(np.clip(t[np.arange(len(y)),y],1e-300,None))
        ent=(-(t*np.log(np.clip(t,1e-300,None))).sum(1)).mean()
        # expected calibration error (10 bins on max prob)
        conf=t.max(1); pred=t.argmax(1); cor=(pred==y)
        bins=np.linspace(0.5,1,11); ece=0
        for a,b in zip(bins[:-1],bins[1:]):
            m=(conf>=a)&(conf<b if b<1 else conf<=b)
            if m.any(): ece+=m.mean()*abs(cor[m].mean()-conf[m].mean())
        print('%-4s %-6s R=%.3f ent=%.3f R/ent=%.2f acc=%.3f meanconf=%.3f ECE=%.3f sacc=%.3f nllmax=%.1f'%(tag,os.path.basename(d),nll.mean(),ent,nll.mean()/ent,cor.mean(),conf.mean(),ece,(s.argmax(1)==y).mean(),nll.max()))
