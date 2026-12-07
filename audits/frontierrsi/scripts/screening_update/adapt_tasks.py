"""Build per-task JSON (`trials` list) for the 918 update trials from results2.json NDJSON."""
import json, sys, os, collections
src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
rows = [json.loads(l) for l in open(src) if l.strip()]
tasks = {r['task']['id']: r['task'] for r in rows if r.get('type') == 'task'}
by = collections.defaultdict(list)
for r in rows:
    if r.get('type') != 'trial': continue
    t = r['trial']
    if t['created_at'] < '2026-11-21T03': continue
    t = dict(t)
    if t.get('started_at') and t.get('finished_at'):
        from datetime import datetime
        f = lambda s: datetime.fromisoformat(s.replace('Z', '+00:00'))
        t['trajectory_duration_seconds'] = (f(t['finished_at']) - f(t['started_at'])).total_seconds()
    by[t['task_id']].append(t)
for tid, trials in by.items():
    name = tasks.get(tid, {}).get('name') or tid.rsplit('-', 1)[0]
    json.dump({'id': tid, 'name': name, 'trials': trials}, open(os.path.join(out, tid + '.json'), 'w'), indent=1)
print(len(by), 'tasks', sum(map(len, by.values())), 'trials')
