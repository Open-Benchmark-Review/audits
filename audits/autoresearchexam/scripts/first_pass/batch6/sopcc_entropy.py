import numpy as np, sys, datetime
p=np.load(sys.argv[1],allow_pickle=False)
coords=p['coords']; draw=p['draw']; print('panel', coords.shape, 'draws', np.unique(draw))
targets={coords[i,0,0].round(12):i for i in range(coords.shape[0])}
d=datetime.date(2019,1,1); found=[]
cands=[]
while d<=datetime.date(2027,12,31):
    cands.append(int(d.strftime('%Y%m%d'))); d+=datetime.timedelta(days=1)
cands += list(range(0,5000))
for e in cands:
    for idx in range(0,240):
        ss=np.random.SeedSequence(entropy=e, spawn_key=(idx,0))
        x=np.random.Generator(np.random.PCG64(ss)).random()
        if round(x,12) in targets:
            found.append((e,idx,targets[round(x,12)]))
    if len(found)>3: break
print('found',found[:10])
