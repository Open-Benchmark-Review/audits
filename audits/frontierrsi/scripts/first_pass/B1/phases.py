import json,glob,sys
F='<FRSI>'
for task in sys.argv[1:]:
  d=json.load(open(glob.glob(F+f'/data/tasks/{task}-*.json')[0]))
  for t in d['trials']:
    pt=t.get('phase_timing') or {}
    ae=(pt.get('agent_execution') or {}).get('duration_sec')
    print(task[:12],t['id'][-3:],t['model'].split('/')[-1][:14],round(t['reward'] or 0,3),t['status'],'agent_sec',ae,'traj_h',round((t.get('trajectory_duration_seconds') or 0)/3600,2),'tools',t.get('total_tool_calls'),'verif_h',round(((pt.get('verifier') or {}).get('duration_sec') or 0)/3600,2),'attempts',t.get('attempts'),t.get('harbor_stage'))
