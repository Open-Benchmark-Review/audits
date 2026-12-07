import json,sys,re,glob,csv
FRSI='<FRSI>'
src=open(FRSI+'/site/data.js').read()
src=src[src.index('{'):src.rstrip().rstrip(';').rindex('}')+1]
d=json.loads(src)
TASKS=sys.argv[1:]
rows=list(csv.DictReader(open(FRSI+'/screen/screen.csv')))
for t in d['tasks']:
    if t['id'] not in TASKS: continue
    print('=====',t['id'],t['metric'],t['direction'],'best',t['best_raw'],t['best_model'],'nop',t['nop'])
    for m in t['models']:
        print('  %-28s %-12s avg=%s'%(m.get('name',m.get('model')),m.get('harness'),m.get('avg')), [(tr.get('reward'),tr.get('raw'),tr.get('status')) for tr in m['trials']])
    rl=glob.glob(FRSI+'/data/tasks/%s-*.json'%t['id'])
    for f in rl:
        j=json.load(open(f))
        for tr in j['trials']:
            sr=[r for r in rows if r['trial']==tr['id']]
            s=sr[0] if sr else {}
            print('   ',tr['id'],tr.get('model'),tr.get('reward'),tr.get('status'),'v',tr.get('task_version'),'sup',tr.get('superseded_by_trial_id'),'leads',{k:s.get(k) for k in ['grader_paths','net_attempt','timing_patch','proc_snoop','web','web_self','intent'] if s.get(k) not in (None,'0','')}, 'traj',s.get('has_traj'),'h',s.get('hours'))
