import json,sys,re
F='<FRSI>'
s=open(F+'/site/data.js').read()
i=s.index('{');j=s.rindex('}')
d=json.loads(s[i:j+1])
tasks=d['tasks'] if 'tasks' in d else d['FRSI']['tasks']
for t in tasks:
  if t['id'] not in sys.argv[1:]:continue
  print(t['id'],{k:v for k,v in t.items() if k!='models'})
  for m in t['models']:
    print('  ',m.get('name') or m.get('model'),m.get('harness'),m.get('effort'),'avg',m.get('avg'),[(x.get('reward'),x.get('raw'),x.get('status')) for x in m['trials']])
