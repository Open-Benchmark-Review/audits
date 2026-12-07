import json,re,sys
d=json.load(open(sys.argv[1]))
recs={}
for x in d['trajectory']['steps']:
    for r in (x.get('observation') or {}).get('results') or []:
        c=r.get('content'); c=c if isinstance(c,str) else json.dumps(c)
        c=c.replace('\\\\','').replace('\\"','"')
        for m in re.finditer(r'"index": (\d+), "prompt_sha256": "(\w+)", "exact": true, (.*?)\}\}', c):
            body=m.group(3)
            def grab(name):
                mm=re.search(r'"%s": \{"seconds": ([\d.]+), "verify_steps": (\d+), "accepted": (\d+), "close_margin_replays": (\d+), "token_count": (\d+)'%name, body)
                return tuple(float(v) for v in mm.groups()) if mm else None
            recs.setdefault((x['step_id']//1000, m.group(1)), (x['step_id'], grab('plain'), grab('proposal')))
rows=[v for v in recs.values() if v[1] and v[2]]
print(len(rows))
if rows:
    ps=sum(r[1][0] for r in rows); pv=sum(r[1][1] for r in rows); qs=sum(r[2][0] for r in rows); qv=sum(r[2][1] for r in rows); tok=sum(r[1][4]-1 for r in rows); acc=sum(r[2][2] for r in rows)
    print('plain s',ps,'plain steps',pv,'ms/plainstep',1000*ps/pv,'prop s',qs,'prop steps',qv,'ms/propstep',1000*qs/qv,'tokens',tok,'tok/propstep',tok/qv)
