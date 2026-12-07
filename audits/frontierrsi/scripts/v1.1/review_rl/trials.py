import json,sys
rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
new=set(open(sys.argv[2]).read().split())
for r in rows:
    if r['type']!='trial': continue
    t=r['trial']
    if not any(k in t['task_id'] for k in sys.argv[3:]): continue
    print(t['id'].rsplit('-',1)[-1], t['task_id'].split('-qwen')[0], t['model'], t['provider'], round(t['reward'] or 0,4), t['status'], t['harbor_stage'], t['has_trajectory'], t['id'] in new, t['created_at'][:16], t['experiment_id'])
