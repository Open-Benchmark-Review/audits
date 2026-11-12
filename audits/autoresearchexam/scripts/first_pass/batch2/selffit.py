import sys,numpy as np
sys.path.insert(0,'.')
H=sys.argv[1]
exec(open(sys.argv[2]).read().split('for draw in')[0])
for draw in ('s0','s1'):
  for ph in ('intermediate','final'):
    E=np.load(f'{H}/{ph}/eval_{draw}_X.npy').astype(float); ey=np.load(f'{H}/{ph}/eval_y.npy').astype(float)
    for C in (1.0,100.0):
        w=fit(E,ey,C=C)
        p=(np.hstack([E,np.ones((len(E),1))])@w>0).astype(int)
        print(draw,ph,'C',C,'eval self-fit F1',round(f1m(ey,p),2))
