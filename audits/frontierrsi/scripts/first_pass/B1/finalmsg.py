import json,sys
d=json.load(open(sys.argv[1])); st=d['trajectory']['steps']
n=int(sys.argv[2]) if len(sys.argv)>2 else 3000
for x in reversed(st):
  m=x.get('message')
  if x.get('source')=='agent' and isinstance(m,str) and len(m)>150: print('['+str(x['step_id'])+']',m[:n]); break
