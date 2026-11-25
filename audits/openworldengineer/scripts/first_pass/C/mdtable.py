import json,sys,statistics as st
s=open(sys.argv[1]).read(); d=json.loads(s[s.index('{'):s.rindex('}')+1]); t=sys.argv[2]
rows=[]
for m,tt in d['results'].items():
    r=tt.get(t)
    if r: rows.append((st.mean(r['scores']),m,st.mean(r['raw']),min(r['raw']),max(r['raw']),sum(1 for x in r['raw'] if x<=float(sys.argv[3])+1e-9),r['n']))
rows.sort(reverse=True)
print('| model | site score | raw mean | min | max | at floor | n |\n|---|---|---|---|---|---|---|')
for mu,m,rm,lo,hi,z,n in rows: print(f'| {m} | {mu:.3f} | {rm:.3f} | {lo:.3f} | {hi:.3f} | {z} | {n} |')
