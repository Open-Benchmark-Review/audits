import json,re,sys
F='<FRSI>'
s=open(F+'/site/data.js').read()
s=s[s.index('{'):s.rindex('}')+1]
d=json.loads(s)
for t in d['tasks']:
    if t['id'] in sys.argv[1:]:
        print(t['id'],{k:v for k,v in t.items() if k!='models'})
        for m in t['models']:
            print('  ',m.get('name') or m.get('model'),m.get('avg'),[(x.get('raw'),x.get('reward'),x.get('status')) for x in m['trials']])
