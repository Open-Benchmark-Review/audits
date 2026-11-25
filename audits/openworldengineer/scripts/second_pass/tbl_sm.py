import json,sys,statistics as st
OWE='<OWE>'
task=sys.argv[1]
idx=json.load(open(OWE+'/site/index.json'))
s=open(OWE+'/site/data.js').read()
d=json.loads(s[s.index('{'):s.rindex('}')+1])
tr=idx['tasks'][task]['trials']
by={}
for t in tr: by.setdefault(t['model'],[]).append(t)
for m,ts in sorted(by.items()):
    ts.sort(key=lambda t:t['attempt'])
    r=d['results'][m][task]
    print(m, 'site', {k:v for k,v in r.items() if k!='raw'} )
    for t in ts:
        if t.get('ended_by')!='submit' or t.get('regraded') or t.get('zeroed') or t.get('reward') in (None,0):
            print('   a%d r=%s end=%s regr=%s zeroed=%s'%(t['attempt'],t['reward'],t.get('ended_by'),t.get('regraded'),t.get('zeroed')))
