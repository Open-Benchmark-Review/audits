import json,sys,difflib
d=json.load(open(sys.argv[1])); st=d['trajectory']['steps']
u=next(x for x in st if 'rl_pool' in json.dumps(x.get('message')))
m=u['message'] if isinstance(u['message'],str) else json.dumps(u['message'])
ref=open(sys.argv[2]).read()
i=m.find('# Design'); m2=m[i:] if i>=0 else m
for l in difflib.unified_diff(ref.splitlines(),m2.splitlines(),lineterm='',n=0): print(l[:300])
