import json, sys
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
pat = sys.argv[2:]
for o in recs:
    if o['type']=='task' and any(p in o['task']['id'] for p in pat):
        t=o['task']; print('TASK', t['id'], t['current_version_id'], t['trial_version_id'], t['total'])
shown=False
for o in recs:
    if o['type']=='trial' and any(p in json.dumps(o)[:500] for p in pat):
        if not shown: print(json.dumps(o)[:4000]); shown=True
