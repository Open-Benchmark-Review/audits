import json,sys,collections
d=json.load(open(sys.argv[1]))
by=collections.defaultdict(list)
for r in d['runs']:
    try: cid=int(r['seed'])
    except: continue
    by[r.get('judge_version')].append(cid)
for k,v in by.items():
    v.sort(); print(k,len(v),'min',v[0],'p5',v[len(v)//20],'p50',v[len(v)//2],'p95',v[-len(v)//20],'max',v[-1])
# overlap: v1.0 runs with cluster id > min v1.1
m11=min(by['v1.1'])
print('v1.0 runs with cid > min v1.1 cid', sum(1 for c in by['v1.0'] if c>m11))
m10=max(by['v1.0']); print('max v1.0', m10, 'v1.1 below that', sum(1 for c in by['v1.1'] if c<m10))
