import json,sys,glob,os
for f in sorted(glob.glob(os.path.join(sys.argv[1],'*.json')), key=lambda f:-(json.load(open(f))['reward_metrics'] or {}).get('auarc',0)):
    d=json.load(open(f)); rm=d['reward_metrics'] or {}
    sr=(d.get('site_runs') or [{}])[0]; pts=sr.get('points') or []
    first='%.2fh'%(pts[0]['seconds']/3600) if pts else '-'
    last=pts[-1] if pts else {}
    print('|',d['model']+(' ('+d['run']+')' if d['run']!='primary' else ''),'| %.4f | %.4f | %.4f |'%(rm.get('auarc',0),rm.get('bestValidationScore',0),rm.get('score',0)), first,'|',sr.get('sourceStatus','(no site record)'),'| rawV=%s rawT=%s'%(last.get('rawValidation'),last.get('rawTestAtBest')))
