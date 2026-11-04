import json,sys,math
def load(p):
    s=open(p).read(); return json.loads(s[s.index('{'):s.rindex('}')+1])
d=load(sys.argv[1]); m=d['modelBenchmarkData']; sd=d['stdData']
# n=2 runs, sample sd s: runs = mean +/- s/sqrt(2)
for bm in m['fable-5.1']:
    out=[]
    for a in ('fable-5.1','opus-5','opus-5.5-max'):
        mu=m[a][bm]['gpqamain']['value']; s=sd[a][bm]['gpqamain']; h=s/math.sqrt(2)
        out.append(f"{a}: {mu-h:6.2f},{mu+h:6.2f}")
    print(f"{bm:16s}  "+"  |  ".join(out))
