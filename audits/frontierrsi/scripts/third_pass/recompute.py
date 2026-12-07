# Referee recomputation of 90%-of-best rewards under counterfactuals (reads nothing from benchmark code).
def rew_max(raw,best): z=0.9*best; return max(0.0,min(1.0,(raw-z)/(best-z)))
def rew_min(raw,best): z=best/0.9; return max(0.0,min(1.0,(z-raw)/(z-best)))
def board(trials,f,maximize=True):
    vals=[v for m in trials.values() for v in m if v is not None]
    best=max(vals) if maximize else min(vals)
    return {m:round(sum(f(v,best) if v is not None else 0 for v in vs)/len(vs),4) for m,vs in trials.items()}
print('== interfaceport (projects/300)')
ip={'Astra':[95,129],'Argon':[129,103],'Carbon':[125,22],'Kimi':[99,100],'Muse':[103,95],'Sol':[97,92]}
for label,mod in [('published',{}),('Argon131 -1',{'Argon':[128,103]}),('Argon131 -2',{'Argon':[127,103]}),('Astra139 -2',{'Astra':[95,127]}),('Carbon140 +5',{'Carbon':[130,22]}),('both co-winners -5',{'Argon':[124,103],'Astra':[95,124]})]:
    t=dict(ip); t.update(mod); print(label, board({k:[x/300 for x in v] for k,v in t.items()},rew_max))
print('window projects', 0.1*129, ' Kimi 24-step pair on 110 items:', 84/110, 60/110, 'spread pp', round(100*(84-60)/110,1), ' 16-step:', 75/110, 73/110)
print('== numpy (projects/300)')
np_={'Astra':[190,121],'Grok':[188,170],'Opus':[174,149]}
for label,mod in [('published',{}),('Astra112 -1',{'Astra':[189,121]}),('Astra112 -2',{'Astra':[188,121]}),('Grok120 +2',{'Grok':[190,170]}),('Grok120 +3',{'Grok':[191,170]})]:
    t=dict(np_); t.update(mod); print(label, board({k:[x/300 for x in v] for k,v in t.items()},rew_max))
print('Fable-119 equiv runs on 140: ', 82/140, 61/140, 'spread', round(100*21/140,1),'pp; window', round(100*0.1*190/300,2),'pp; graded same hand-in raw 0.2467 or 0.25; base 0.43')
print('== model-shape (ms, minimize)')
ms={'Sol':[None,624.815],'Astra':[None,653.428],'Opus':[657.863,749.098]}
print('published', board(ms,rew_min,False))
ms2={'Sol':[667.17,624.815],'Astra':[638.61,653.428],'Opus':[657.863,749.098]}
print('failed trials at dev raw', board(ms2,rew_min,False))
for f in (0.99,1.01,1.04):
    print(' dev x',f, board({'Sol':[667.17*f,624.815],'Astra':[638.61*f,653.428],'Opus':[657.863,749.098]},rew_min,False))
print('== speculative (ms/token, minimize)')
sp={'Fable':[9.878943,10.490652],'Sol':[11.749822,10.097174],'Opus':[10.688404,10.855356]}
print('published', board(sp,rew_min,False), 'zero point', 9.878943/0.9, 'Sol97 excess %', round(100*(11.749822/(9.878943/0.9)-1),2))
plain97=227.98431/9573*1000
for name,pl in [('106',18.20),('107',19.45),('108 max',20.77),('104',21.75)]:
    for carry in (1.0,0.5,0.35):
        f=1-carry*(1-pl/plain97)
        t=dict(sp); t['Sol']=[11.749822*f,10.097174]
        print(f' Sol97 in {name} container (plain {pl}), carry {carry}: raw {11.749822*f:.3f}', board(t,rew_min,False))
print('plain97 ms/tok', round(plain97,2), 'gap vs others %', [round(100*(plain97/x-1),1) for x in (18.20,19.45,20.31,19.09,20.77)])
