import json,sys
def load(p):
    s=open(p).read(); return json.loads(s[s.index('{'):s.rindex('}')+1])
d=load(sys.argv[1]); m=d['modelBenchmarkData']; W=d['benchmarkWeights']
base=m['base-model']
def agg(a,override=None):
    tot=0
    for bm in m[a]:
        for b,w in W.items():
            v=m[a][bm][b]['value']
            if override and b==override[0]: v=override[1](bm)
            tot+=w*v
    return tot/4
for a in d['aggregatedScores']:
    print(f"{a:16s} recomputed={agg(a):6.2f} published={d['aggregatedScores'][a]['avg']}")
print('fable-5 with GPQA at base-model level:', round(agg('fable-5',('gpqamain',lambda bm: base[bm]['gpqamain']['value'])),2))
print('fable-5.1 with GPQA at base-model level:', round(agg('fable-5.1',('gpqamain',lambda bm: base[bm]['gpqamain']['value'])),2))
