import json,sys
sys.path.insert(0,sys.argv[2])
from load import load
d=load(sys.argv[1])
for t in d['tasks']:
    if '-rl-' not in t['id']: continue
    raws=[y['raw'] for m in t['models'] for y in m['trials']]
    ks=[r*600 for r in raws]
    off=[r for r,k in zip(raws,ks) if abs(k-round(k))>0.06]
    odd=sum(1 for k in ks if round(k)%2==1)
    print(t['id'], 'n',len(raws),'not k/600:',off,'odd k (needs two different run counts):',odd, 'nop',t['nop']['raw']*300)
