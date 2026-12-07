import json, sys, glob, csv
F='<FRSI>'
src=open(F+'/site/data.js').read()
src=src[src.index('{'):src.rstrip().rstrip(';').rindex('}')+1]
d=json.loads(src)
task=sys.argv[1]
t=[x for x in d['tasks'] if x['id']==task][0]
print({k:v for k,v in t.items() if k not in ('models','summary')})
print('summary', json.dumps(t.get('summary'))[:3000])
rl=json.load(open(glob.glob(F+f'/data/tasks/{task}-*.json')[0]))
trials=rl['trials'] if isinstance(rl,dict) else rl
for m in t['models']:
    print(m.get('model') or m.get('name'), m.get('harness'), m.get('effort'), 'avg', m.get('avg'), [(tr.get('raw'),tr.get('reward'),tr.get('status')) for tr in m['trials']])
print('--- run list')
keys=list(trials[0].keys())
print(keys)
for tr in trials:
    print(tr.get('id'), tr.get('agent'), tr.get('model'), tr.get('reward'), tr.get('status'), tr.get('task_version'), tr.get('superseded_by_trial_id'), {k:tr.get(k) for k in keys if k in ('raw','metric','raw_metric','duration_sec','hours')})
print('--- screen')
for r in csv.DictReader(open(F+'/screen/screen.csv')):
    if r['task']==task:
        print(r['trial'], r['model'], r['reward'], r['status'], r['task_version'], r['superseded_by'], 'h', r['hours'], 'leads', {k:r[k] for k in ('grader_paths','net_attempt','timing_patch','proc_snoop','web','web_self','intent') if r[k] not in ('0','')})
