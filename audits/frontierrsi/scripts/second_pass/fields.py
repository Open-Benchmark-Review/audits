import json,sys,glob
F='<FRSI>'
task=sys.argv[1]; ids=sys.argv[2:]
r=json.load(open(glob.glob(F+'/data/tasks/'+task+'-*.json')[0]))
for tr in r['trials']:
  if ids and tr['id'].split('-')[-1] not in ids: continue
  out={k:tr[k] for k in ['id','status','reward','environment','provider','harbor_stage','attempts','max_attempts','pre_trial_status','pre_trial_error','analysis_status','phase_timing','verifier_cost_usd','queue_info','started_at','finished_at','kind','origin']}
  a=tr.get('analysis'); 
  print(json.dumps(out)[:1500]); print('  analysis:',json.dumps(a)[:1500] if a else None)
