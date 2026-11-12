import json,re,sys,glob,os
# usage: curves.py web ws_task_dir site_name
web,tdir,name=sys.argv[1:4]
s=open(web+'/site-data.js').read(); site,_=json.JSONDecoder().raw_decode(s[s.index('{'):])
names=[t['name'] for t in site['tasks']]
idx=names.index(name)
for f in sorted(glob.glob(os.path.join(tdir,'runs','*.json'))):
    r=json.load(open(f))
    rm=r['reward_metrics']
    print('%-20s %-8s auarc=%.4f test=%s val=%s'%(r['model'],r['run'],rm.get('auarc') or -1,rm.get('score'),rm.get('bestValidationScore')))
    for sr in (r.get('site_runs') or []):
        pts=sr.get('points') or []
        print('    ', sr['status'], 'ext',sr['extension'], ' '.join('%.2fh:v%.3f/t%.3f(raw %s/%s)'%(p['seconds']/3600,p['bestValidation'] or 0,p['testAtBest'] or 0,p.get('rawValidation'),p.get('rawTestAtBest')) for p in pts[:int(sys.argv[4]) if len(sys.argv)>4 else 8]))
for fn,var in [('argon-live-data.js','ARGON_LIVE'),('live-leaderboard.js','GROK_LIVE'),('live-leaderboard.js','OPUS_LIVE')]:
    s=open(web+'/'+fn).read(); m=re.search('const '+var+'=',s); d,_=json.JSONDecoder().raw_decode(s[m.end():])
    r=d['runs'][idx]
    print(var, ' '.join('%.2fh:%.3f'%(p['seconds']/3600,p['value']) for p in r['points']))
