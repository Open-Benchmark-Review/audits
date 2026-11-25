import sys; sys.path.insert(0,'<OWE>/review/scratch/verify')
from load import *
import statistics as st, json, gzip, math
OWE='<OWE>'
T='b300-attention-engine'
idx=index()['tasks'][T]['trials']
by={}
for t in idx: by.setdefault(t['model'],[]).append(t)
rows=[]
for m,ts in by.items():
    ts=sorted(ts,key=lambda t:t['attempt'])
    rew=[t['reward'] for t in ts]
    tr=[];sp=[]
    for t in ts:
        d=json.load(gzip.open(OWE+'/traj/'+t['file']))
        v=(d.get('metric') or {}).get('value')
        sp.append(v)
        tr.append(0.0 if v is None else min(1,max(0,(v-1)/5.2)))
    zero=[(t['attempt'],t['ended_by']) for t in ts if t['reward']==0]
    rows.append((m,st.mean(rew),st.mean(tr),rew,sp,zero,[t['attempt'] for t in ts if t.get('zeroed')]))
rows.sort(key=lambda r:-r[1])
for m,a,b,rew,sp,z,ze in rows:
    print(f"{m:22s} reward {a:.3f} task_reward(trace speedups) {b:.3f} zeros {z} zeroed {ze}")
json.dump([[r[0],r[3],r[4],[x for x in r[6]]] for r in rows],open('b300_rows.json','w'))
