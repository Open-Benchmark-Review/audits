import json,sys,glob
F='<FRSI>'
for task in sys.argv[1:]:
  r=json.load(open(glob.glob(F+'/data/tasks/'+task+'-*.json')[0]))
  print('==',task)
  for tr in sorted(r['trials'],key=lambda t:int(t['id'].split('-')[-1])):
    p=tr.get('phase_timing') or {}
    g=lambda k:(p.get(k) or {}).get('duration_sec')
    print('  %3s %-28s %-8s %-7s rew=%-6s agent=%-8s verif=%-8s env=%s'%(tr['id'].split('-')[-1],tr['model'],tr['status'],tr['environment'],round(tr['reward'] or 0,3),g('agent_execution'),g('verifier'),g('environment_setup')))
