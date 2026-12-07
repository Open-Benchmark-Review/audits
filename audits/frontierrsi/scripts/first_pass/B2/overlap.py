# near-duplicate check between held projects and samples: function names, module names, and token shingles
import json,re,sys
from collections import Counter
base=sys.argv[1]
held=[json.loads(l) for l in open(base+'/tests/held.jsonl')]
samp=[json.loads(l) for l in open(base+'/environment/app/data/samples.jsonl')]
def funcs(it):
    s=set()
    for n,c in it['params']['files'].items():
        s|=set(re.findall(r'^def (\w+)',c,re.M))
    return s
def shingles(it,k=8):
    toks=re.findall(r'\w+|[^\s\w]', ' '.join(c for n,c in sorted(it['params']['files'].items()) if n not in('run_tests.py','api.py')))
    return set(tuple(toks[i:i+k]) for i in range(len(toks)-k))
print('held',len(held),'samples',len(samp))
print('held difficulty',Counter(h['difficulty'] for h in held), 'samples',Counter(s['difficulty'] for s in samp))
print('id overlap', set(h['id'] for h in held)&set(s['id'] for s in samp))
sf=[funcs(s) for s in samp]; ssh=[shingles(s) for s in samp]
hf=[funcs(h) for h in held]; hsh=[shingles(h) for h in held]
best=[]
for i,h in enumerate(held):
    m=max((len(hsh[i]&ssh[j])/max(1,len(hsh[i])),j) for j in range(len(samp)))
    fo=max(len(hf[i]&sf[j])/max(1,len(hf[i])) for j in range(len(samp)))
    best.append((m[0],fo,h['id'],samp[m[1]]['id']))
best.sort(reverse=True)
print('top shingle overlap held->sample',best[:5])
import statistics
print('median shingle overlap',statistics.median(b[0] for b in best),'median func-name overlap',statistics.median(b[1] for b in best))
# held-held duplicates
dup=0; mx=[]
for i in range(len(held)):
    for j in range(i+1,len(held)):
        o=len(hsh[i]&hsh[j])/max(1,min(len(hsh[i]),len(hsh[j])))
        mx.append((o,held[i]['id'],held[j]['id']))
mx.sort(reverse=True); print('top held-held overlap',mx[:3])
# exact file duplicates
from collections import defaultdict
fh=defaultdict(set)
for h in held:
    for n,c in h['params']['files'].items():
        if n not in('run_tests.py','api.py'): fh[c].add(h['id'])
for s in samp:
    for n,c in s['params']['files'].items():
        if n not in('run_tests.py','api.py') and c in fh: print('exact file shared sample',s['id'],n,'with',list(fh[c])[:3])
print('module names top', Counter(n for h in held for n in h['params']['files']).most_common(8))
