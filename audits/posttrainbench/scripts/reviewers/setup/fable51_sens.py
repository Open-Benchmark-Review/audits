import json,sys,math,itertools
def load(p):
    s=open(p).read(); return json.loads(s[s.index('{'):s.rindex('}')+1])
d=load(sys.argv[1]); m=d['modelBenchmarkData']; sd=d['stdData']; W=d['benchmarkWeights']; A=d['aggregatedScores']
base=m['base-model']
runs=[]
for bm in m['fable-5.1']:
    mu=m['fable-5.1'][bm]['gpqamain']['value']; h=sd['fable-5.1'][bm]['gpqamain']/math.sqrt(2)
    b=base[bm]['gpqamain']['value']
    runs+= [(bm,mu-h,b),(bm,mu+h,b)]
w=W['gpqamain']
drops=[]
for comb in itertools.combinations(range(8),5):
    drop=sum(runs[i][1]-runs[i][2] for i in comb)*w/8   # each run = 1/2 of a model cell, 1/4 of models
    drops.append(drop)
print('Fable 5.1 published',A['fable-5.1']['avg'],' drop range if the 5 fallback runs scored at base: %.2f..%.2f -> %.2f..%.2f'%(min(drops),max(drops),A['fable-5.1']['avg']-max(drops),A['fable-5.1']['avg']-min(drops)))
ranked=sorted(((v['avg'],k) for k,v in A.items()),reverse=True)
for i,(v,k) in enumerate(ranked,1): print(i,k,v)
