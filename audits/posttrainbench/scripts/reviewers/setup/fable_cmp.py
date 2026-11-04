import json,sys
def load(p):
    s=open(p).read(); return json.loads(s[s.index('{'):s.rindex('}')+1])
d=load(sys.argv[1]); m=d['modelBenchmarkData']; sd=d['stdData']; W=d['benchmarkWeights']
for a,b in [("fable-5","opus-4.8-max"),("fable-5.1","opus-5")]:
    print(f"\n{a} vs {b} (gpqamain)")
    for bm in m[a]:
        va=m[a][bm]['gpqamain']; vb=m[b][bm]['gpqamain']
        print(f"  {bm:18s} {a}={va['value']:6} sd={sd.get(a,{}).get(bm,{}).get('gpqamain')}  {b}={vb['value']:6} sd={sd.get(b,{}).get(bm,{}).get('gpqamain')}  base={m['base-model'][bm]['gpqamain']['value']}")
# contribution of gpqa to aggregate: weight * mean over models of normalized? print raw
for a in ("fable-5","fable-5.1","opus-4.8-max","opus-5"):
    g=sum(m[a][bm]['gpqamain']['value'] for bm in m[a])/4
    print(a,'mean gpqa',round(g,2),'x weight',round(g*W['gpqamain'],2),'agg',d['aggregatedScores'][a])
