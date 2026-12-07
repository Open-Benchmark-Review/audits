import json,sys,glob
for f in sys.argv[1:]:
    d=json.load(open(f))
    print('==',f.split('/')[-1])
    for t in d['trials']:
        print(t['id'], t.get('model'), t.get('reward'), t.get('status'), t.get('task_version'), t.get('superseded_by_trial_id'), {k:v for k,v in t.items() if 'time' in k or 'start' in k or 'end' in k or 'verif' in k})
