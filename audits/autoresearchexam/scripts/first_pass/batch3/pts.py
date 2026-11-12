import json,sys,glob,os
d=sys.argv[1]
for f in sorted(glob.glob(os.path.join(d,'runs','*.json'))):
    r=json.load(open(f))
    sr=r.get('site_runs') or []
    for s in sr:
        pts=s.get('points') or []
        line=[]
        for p in pts:
            line.append('%d:%.0fh %.3f/%.3f'%(p['iteration'],p['seconds']/3600,p['bestValidation'] or 0,p['testAtBest'] or 0))
        print(r['model'],'|',' '.join(line[:60]))
