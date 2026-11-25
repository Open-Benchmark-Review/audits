import json,sys,statistics as st,random
s=open(sys.argv[2]).read(); i=s.index('window.RWE_DATA = ')+len('window.RWE_DATA = ')
D,_=json.JSONDecoder().raw_decode(s[i:])
for t in sys.argv[3:]:
    rows=[]
    for m,r in D['results'].items():
        sc=[x for x in r[t]['scores'] if x is not None]
        rows.append((st.mean(sc),st.stdev(sc),m,sc))
    rows.sort(reverse=True)
    print('==',t)
    for mu,sd,m,sc in rows[:6]: print(f"  {m:20} mean={mu:.3f} sd={sd:.3f} se={sd/len(sc)**.5:.3f}")
    # bootstrap prob that top model stays top
    random.seed(0); wins={}
    for _ in range(4000):
        b=[(st.mean(random.choices(sc,k=len(sc))),m) for mu,sd,m,sc in rows]
        w=max(b)[1]; wins[w]=wins.get(w,0)+1
    print('  bootstrap winner freq:',{k:round(v/4000,3) for k,v in sorted(wins.items(),key=lambda x:-x[1])[:4]})
