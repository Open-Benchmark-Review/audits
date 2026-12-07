import json,sys,re
F='<FRSI>/site/data.js'
s=open(F).read(); s=s[s.index('{'):s.rindex('}')+1]
d=json.loads(s)
for t in d['tasks']:
    if t['id'] not in sys.argv[1:]: continue
    print('==',t['id'],{k:v for k,v in t.items() if k!='models'})
    for m in t['models']:
        print('  ',m.get('model') or m.get('name'), m.get('harness'), m.get('effort'), 'avg',m.get('avg'), [(x.get('reward'),x.get('raw'),x.get('status')) for x in m['trials']])
