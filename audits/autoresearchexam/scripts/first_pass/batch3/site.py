import json,sys
s=open(sys.argv[1]).read(); i=s.index('{')
site,_=json.JSONDecoder().raw_decode(s[i:])
for t in site['tasks']:
    if sys.argv[2].lower() in (t['name']+json.dumps([m.get('sourceFile') for m in t['models']])).lower():
        print('TASK',t['name'], {k:v for k,v in t.items() if k!='models'} )
        for m in t['models']:
            pts=m.get('points') or []
            print(' ',m.get('model'),m.get('sourceFile'),m.get('status'),m.get('extension'),m.get('submissions'),'npts',len(pts), 'last', (pts[-1]['bestValidation'],pts[-1]['testAtBest']) if pts else None)
