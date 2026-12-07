# plain (target-only) decode on the identical trusted probe: 40 dev prompts, 256 max-new, 9573 timed tokens
plain={'97':227.98431138699743/9573*1000,'106a':174.1940763359944/9573*1000,'106b':180.07137565799712/9573*1000,
       '107':186.1772168339976/9573*1000,'108':198.79274100300154/9573*1000}
for k,v in plain.items(): print('plain',k,round(v,3))
print('Opus104 (20 prompts, 4726 tok):',round(102.8122234889961/4726*1000,3),round(101.73445648100005/4726*1000,3))
print('ratio 97/106a',plain['97']/plain['106a'],'97/107',plain['97']/plain['107'],'97/108',plain['97']/plain['108'])
raw={'Fable':{'107':9.878943214035342,'108':10.490651630614163},'Sol':{'97':11.749821680431344,'106':10.097173755411305},
     'Opus':{'104':10.6884,'105':10.85536},'Argon':{'a':12.17206,'b':11.73372},'Grok':{'a':15.23991,'b':15.73915},
     'Muse':{'a':14.42828,'b':14.0327},'Astra':{'a':11.5996,'b':19.72154},'Carbon':{'a':11.20021,'b':17.88935},'Kimi':{'a':22.5844,'b':13.29115}}
def score(raw):
    b=min(v for m in raw.values() for v in m.values()); z=b/0.9
    return round(b,3),{m:round(sum(min(1,max(0,(z-v)/(z-b))) for v in d.values())/2,3) for m,d in raw.items()}
def show(name,r):
    b,s=score(r); w=max(s,key=s.get); print(name,'best',b,'winner',w,{k:v for k,v in s.items() if v>0})
show('published',raw)
import copy
# S1: only Sol 97 rescaled to other containers' plain speed
for ref_name,ref in [('106a',plain['106a']),('107',plain['107']),('108',plain['108']),('107b 20.31',20.31),('Opus104 21.64',21.64)]:
    r=copy.deepcopy(raw); r['Sol']['97']=raw['Sol']['97']*ref/plain['97']; print(' Sol97 normalized to',ref_name,round(r['Sol']['97'],3),end=' | '); show('',r)
# threshold container speed for Sol 97 to flip winner
for p in [20.0,20.5,20.8,21.0]:
    r=copy.deepcopy(raw); r['Sol']['97']=raw['Sol']['97']*p/plain['97']; b,s=score(r); print('  plain',p,'Sol',s['Sol'],'Fable',s['Fable'])
# S2: normalize every trial with known container plain speed to 19.5 ms
ref=19.5; pk={'97':plain['97'],'106':(plain['106a']+plain['106b'])/2,'107':plain['107'],'108':plain['108'],'104':21.64}
r=copy.deepcopy(raw)
for m in r:
    for t in r[m]:
        if t in pk: r[m][t]=raw[m][t]*ref/pk[t]
print('S2 normalized (known plain only):',{m:{t:round(v,3) for t,v in d.items()} for m,d in r.items() if m in('Fable','Sol','Opus')}); show('S2',r)
# speedup-ratio view
print('dev speedups: Sol97 1.894, Sol106 1.724, Fable107 ~1.91, Fable108 1.774(full1), Opus104 1.92(20 prompts)')
# minimal: would Sol97 still be zeroed if proposal latency scaled by only a fraction f of the container slowdown?
for f in [0.25,0.5,0.75,1.0]:
    s=1+f*(plain['97']/plain['107']-1); v=raw['Sol']['97']/s; print(' fraction',f,'Sol97 ->',round(v,3),'reward vs fixed anchor', round(min(1,max(0,(9.878943214035342/0.9-v)/(9.878943214035342/0.9-9.878943214035342))),3))
