import json,sys,glob,os
for f in sorted(glob.glob(sys.argv[1]+'/*.json')):
  d=json.load(open(f))
  im=d['index_metrics'] or {}; rm=d['reward_metrics'] or {}
  sr=d['site_runs']
  sc=d['screen'] or {}
  line=f"{os.path.basename(f)[:-5]:28s} code={d['codename']:12s} auarc={rm.get('auarc')!s:.6} bestVal={rm.get('bestValidationScore')!s:.6} score={rm.get('score')!s:.6} msgs={d['n_messages']} submits={sc.get('submits')} handoffs={sc.get('handoffs')}"
  print(line)
  if sr:
    for r in sr:
      print('   site:',r.get('status'),r.get('sourceStatus'),'ext=',r.get('extension'),'subs=',r.get('submissions'),'workH=%.1f'%(r.get('workHours') or 0),'act%%=%.0f'%(r.get('activeTimePercent') or 0))
      pts=r.get('points') or []
      print('   pts:',' '.join('%.1fh:v%.3f/t%.3f(raw %.4g/%.4g)'%(p['seconds']/3600,p['bestValidation'],p['testAtBest'],p.get('rawValidation') or float('nan'),p.get('rawTestAtBest') or float('nan')) for p in pts))
  if d['leads']:
    for k,v in d['leads'].items(): print('   lead',k,len(v),[x[0] for x in v][:12])
  print('   tail:',(sc.get('tail') or '')[-150:])
