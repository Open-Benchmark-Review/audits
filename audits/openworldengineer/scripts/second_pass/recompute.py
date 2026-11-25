import json,random,statistics as st
OWE='<OWE>'
idx=json.load(open(OWE+'/site/index.json'))
def raw(task):
    out={}
    for t in idx['tasks'][task]['trials']: out.setdefault(t['model'],{})[t['attempt']]=t['reward']
    return out
mean=lambda xs: sum(xs)/len(xs)
def boot(a,b,n=20000,seed=1):
    r=random.Random(seed); w=0
    for _ in range(n):
        if mean([r.choice(a) for _ in a])>mean([r.choice(b) for _ in b]): w+=1
    return w/n
print('=== smollm2')
R=raw('smollm2-long-context')
astra7=[v for k,v in sorted(R['gpt-6-2-astra'].items()) if v is not None]
fable=list(R['claude-fable-5-2'].values())
print('astra7',round(mean(astra7),4),'sum',round(sum(astra7),4),'fable',round(mean(fable),4))
for x in (0,0.6,0.627,0.884,0.95,0.982,1.0):
    a=astra7+[x]; print(' a06=%.3f astra=%.4f margin=%.4f P(astra>fable)=%.3f'%(x,mean(a),mean(a)-mean(fable),boot(a,fable)))
print(' 7-att P', boot(astra7,fable))
# all models ranking
ms={m:mean([v for v in d.values() if v is not None]) for m,d in R.items()}
print(sorted(ms.items(),key=lambda x:-x[1])[:4])
print('=== stateful-parquet (raw -> site = clip((raw-0.1625)/0.8375))')
R=raw('stateful-parquet')
site=lambda r: max(0.0,min(1.0,(r-0.1625)/0.8375))
def tscore(m,over={}):
    d=dict(R[m]); d.update(over); return mean([site(v) for v in d.values()])
base={m:tscore(m) for m in R}
rank=sorted(base,key=lambda m:-base[m])
for i,m in enumerate(rank[:8]): print(i+1,m,round(base[m],3))
f=R['claude-fable-5-2']; nf=[v for v in f.values() if v>0.16]; nfm=mean(nf)
print('fable5.2 nonfloor raw', [round(v,3) for v in nf], 'mean', round(nfm,4))
s=R['gpt-6-1-sol']; ns=[v for v in s.values() if v>0.16]; nsm=mean(ns); print('sol nonfloor mean',round(nsm,4))
scen={
 'A fable a5,a7 -> nonfloor mean':{'claude-fable-5-2':{5:nfm,7:nfm}},
 'B fable a5,a7,a8 -> nonfloor mean':{'claude-fable-5-2':{5:nfm,7:nfm,8:nfm}},
 'C fable a5,a7,a8 -> min nonfloor (0.545)':{'claude-fable-5-2':{5:min(nf),7:min(nf),8:min(nf)}},
 'D fable a5,a7,a8 -> best (0.78)':{'claude-fable-5-2':{5:max(nf),7:max(nf),8:max(nf)}},
 'E sol a3 -> nonfloor mean':{'gpt-6-1-sol':{3:nsm}},
}
for name,ov in scen.items():
    sc=dict(base)
    for m,o in ov.items(): sc[m]=tscore(m,o)
    rk=sorted(sc,key=lambda m:-sc[m])
    print(name, {m:round(sc[m],3) for m in ov}, 'rank', {m:rk.index(m)+1 for m in ov}, 'winner',rk[0],round(sc[rk[0]],3),'2nd',rk[1],round(sc[rk[1]],3))
