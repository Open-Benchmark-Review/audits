import json,math
F='<FRSI>/site/data.js'
s=open(F).read(); d=json.loads(s[s.index('{'):s.rindex('}')+1])
T=['pt-interfaceport-easy-rl-qwen3-4b','pt-multifile-rl-qwen3-4b','pt-multifile-numpy-rl-qwen3-4b','pt-multifile-scipy-rl-qwen3-4b','pt-chained-rl-qwen3-4b']
def rew(r,b): return min(1,max(0,(r-0.9*b)/(0.1*b)))
for t in d['tasks']:
    if t['id'] not in T: continue
    b=t['best_raw']; nop=t['nop']['raw']
    rows=[]
    for m in t['models']:
        raws=[x['raw'] if x['raw'] is not None else 0.0 for x in m['trials']]
        rows.append((m['model'],raws,sum(raws)/2,m['avg']))
    print('==',t['id'],'best',b,'nop',nop,'zero-threshold',round(0.9*b,4),'nop/best',round(nop/b,3))
    se=math.sqrt(b*(1-b)/300); print('   binomial SE at best (n=300)',round(se,4),'window 0.1*best',round(0.1*b,4),'window/SE',round(0.1*b/se,2),' SE of diff of two runs',round(se*math.sqrt(2),4))
    byraw=sorted(rows,key=lambda r:-r[2]); bylb=sorted(rows,key=lambda r:-r[3])
    print('   by mean raw:',[(r[0],round(r[2],4)) for r in byraw[:5]])
    print('   by leaderboard:',[(r[0],round(r[3],3)) for r in bylb[:5]])
    allr=sorted([x for r in rows for x in r[1]],reverse=True)
    print('   top raws',allr[:6],' trials >0 reward',sum(1 for x in allr if x>0.9*b), ' within 1 SE of best', sum(1 for x in allr if x>=b-se))
    # sensitivity: remove best trial -> next best becomes anchor
    b2=allr[1]
    alt=sorted([(r[0],sum(rew(x,b2) for x in r[1])/2) for r in rows],key=lambda z:-z[1])
    print('   if best trial were 2nd-best value',b2,':',[(a,round(v,3)) for a,v in alt[:4]])
    # if best trial scored one SE lower
    bb=b-se
    alt=[]
    for r in rows:
        rr=[x if x!=b else bb for x in r[1]]
        alt.append((r[0],rr))
    nb=max(x for _,rr in alt for x in rr)
    alt=sorted([(a,sum(rew(x,nb) for x in rr)/2) for a,rr in alt],key=lambda z:-z[1])
    print('   if best trial(s) 1 SE lower (anchor',round(nb,4),'):',[(a,round(v,3)) for a,v in alt[:4]])
