import numpy as np, sys
for p in sys.argv[1:]:
    d=np.load(p)
    ep=d['episode']; r=d['reward'].astype(float); v=d['valid']; mu=d['mask_used']
    E=ep.max()+1
    ret=np.bincount(ep,weights=r,minlength=E)
    clean=np.array([np.all(v[ep==e]==mu[ep==e]) for e in range(E)])
    lens=np.bincount(ep,minlength=E)
    print(p.split('/')[-1],'episodes',E,'len mean',lens.mean(),'return clean-mask mean %.2f (n=%d)  corrupted-mask mean %.2f (n=%d)'%(ret[clean].mean(),clean.sum(),ret[~clean].mean(),(~clean).sum()))
