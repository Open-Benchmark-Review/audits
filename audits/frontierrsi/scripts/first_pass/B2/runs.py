import json,glob,sys
D='<FRSI>/data/tasks/'
for t in sys.argv[1:]:
    f=glob.glob(D+t+'-*.json')[0]
    d=json.load(open(f))
    print('==',t, 'cur',d.get('current_version'),'trialv',d.get('trial_version'),'total',d.get('total'),'failed',d.get('failed'), 'verdict',str(d.get('verdict'))[:300])
    for x in d['trials']:
        pt=x.get('phase_timing') or {}
        v=(pt.get('verifier') or {}).get('duration_sec')
        print(' ',x['id'].split('-')[-1],x.get('agent'),x.get('model'),x.get('reward'),x.get('status'),'v',x.get('task_version_id','').split('-')[-1],'sup',x.get('superseded_by_trial_id'),'calls',x.get('total_tool_calls'),'dur',x.get('trajectory_duration_seconds'),'verif_s',v, 'err', str(x.get('error') or x.get('exception') or '')[:100])
