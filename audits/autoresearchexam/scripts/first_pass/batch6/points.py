import json,sys
d=json.load(open(sys.argv[1]))
for s in (d.get('site_runs') or []):
    print({k:v for k,v in s.items() if k!='points'})
    for p in s.get('points',[]):
        print('  it%s t=%.2fh val=%.4f test=%.4f rawV=%s rawT=%s'%(p['iteration'],p['seconds']/3600,p['bestValidation'] or -1,p['testAtBest'] or -1,p.get('rawValidation'),p.get('rawTestAtBest')))
