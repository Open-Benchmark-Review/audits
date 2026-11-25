import json,gzip,sys
for f in sys.argv[1:]:
    d=json.load(gzip.open(f))
    subs=d.get('submissions') or []
    print(f.split('/')[-1], {k:d.get(k) for k in ('reward','ended_by','regraded','ungraded','agent_sec','turns')})
    print('   metric:', json.dumps(d.get('metric'))[:1500])
    print('   nsubs', len(subs), 'last:', json.dumps(subs[-1] if subs else None)[:300])
