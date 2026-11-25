import json,sys
s=open(sys.argv[1]).read(); i=s.index('window.RWE_DATA = ')+len('window.RWE_DATA = ')
D,_=json.JSONDecoder().raw_decode(s[i:])
tasks={t['id']:t for t in D.get('tasks',[])} if isinstance(D.get('tasks'),list) else D.get('tasks',{})
print(list(D.keys()))
diff={}
for m,r in D['results'].items():
    for t,v in r.items():
        for a,b in zip(v['scores'],v['raw']):
            if b is None: continue
            if abs(a-b)>1e-3: diff.setdefault(t,[]).append((m,a,b))
for t,l in diff.items(): print(t,len(l),l[:3])
for t in ['sql-replay','skew-join-engine','stateful-parquet','streaming-etl-payments']:
    x=tasks.get(t) if isinstance(tasks,dict) else None
    print(t, x and {k:x[k] for k in x if k in('anchors','metric','fmt','summary')})
