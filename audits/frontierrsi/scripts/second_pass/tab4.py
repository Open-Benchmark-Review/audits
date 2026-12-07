import json,re,sys,glob
F='<FRSI>'
s=open(F+'/site/data.js').read()
s=s[s.index('{'):s.rindex('}')+1]
d=json.loads(s)
for t in d['tasks']:
  if t['id'] not in sys.argv[1:]: continue
  print('==',t['id'],t.get('metric'),t.get('direction'),'best',t['best_raw'],t['best_model'],'nop',t.get('nop'))
  for m in t['models']:
    print('  %-18s avg=%.3f'%(m['name'] if 'name' in m else m.get('model'),m['avg']), [(tr.get('raw'),round(tr.get('reward') or 0,3),tr.get('status')) for tr in m['trials']])
  rl=glob.glob(F+'/data/tasks/'+t['id']+'-*.json')[0]
  r=json.load(open(rl))
  keys=list(r['trials'][0].keys()); print(keys)
  for tr in r['trials']:
    print('   ',tr['id'][-3:],tr.get('model'),tr.get('reward'),tr.get('status'),tr.get('environment'),tr.get('superseded_by_trial_id'),{k:v for k,v in tr.items() if 'time' in k.lower() or 'sec' in k.lower() or 'dur' in k.lower()})
