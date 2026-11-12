import sys,gzip,json
S=[]
for p in sys.argv[1:]:
    with gzip.open(p,'rt') as f: S.append(set(json.loads(l)['text'] for l in f))
names=[p.split('/')[-1] for p in sys.argv[1:]]
for i in range(len(S)):
    for j in range(i+1,len(S)):
        print(names[i],names[j],len(S[i]),len(S[j]),len(S[i]&S[j]))
