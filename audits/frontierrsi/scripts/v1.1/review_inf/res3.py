import json, sys
from collections import Counter
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
pat = sys.argv[2]
rows=[]
for o in recs:
    if o['type']=='trial' and o['trial']['task_id'].startswith(pat):
        t=o['trial']; rows.append(t)
print(Counter((t['experiment_id'], t['task_version_id']) for t in rows))
rows.sort(key=lambda t:(t['model'], t['id']))
for t in rows:
    print(t['id'].split('-')[-1], t['model'][:34].ljust(34), t['provider'][:10].ljust(10), t['status'], t['reward'], t['experiment_id'], t['task_version_id'].split('-')[-1], t['has_trajectory'], t.get('failure_kind'), t['started_at'][5:16], t['finished_at'][5:16] if t['finished_at'] else None, t['attempts'])
