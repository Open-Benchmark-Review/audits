import json,re,sys,glob,collections
F='<FRSI>'
pref=sys.argv[1]
recs=collections.defaultdict(set)
for fn in sorted(glob.glob(F+'/data/traj/'+pref+'*.json')):
    tid=fn.split('/')[-1][:-5]
    d=json.load(open(fn))
    t=d.get('trajectory') or {}; st=t.get('steps') or []
    for s in st:
        obs=(s.get('observation') or {}).get('results') or []
        for r in obs:
            c=r.get('content'); c=c if isinstance(c,str) else json.dumps(c)
            for m in re.finditer(r'artifact_sha256["\']?\s*[:=]\s*["\']?([0-9a-f]{64})',c):
                w=c[m.start():m.start()+800]
                cm=re.search(r'case_id["\']?\s*[:=]\s*["\']?([\w\-\.]+)',w)
                sm=re.search(r'seed["\']?\s*[:=]\s*["\']?(\d+)',w)
                um=re.search(r'success["\']?\s*[:=]\s*["\']?(\w+)',w)
                es=re.search(r'episode_status["\']?\s*[:=]\s*["\']?(\w+)',w)
                recs[(tid,m.group(1)[:12],cm and cm.group(1),sm and sm.group(1))].add((um and um.group(1), es and es.group(1)))
tot=collections.defaultdict(list)
for k,v in sorted(recs.items(),key=str):
    print(k,v)
