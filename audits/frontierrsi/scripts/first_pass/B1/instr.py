import json,sys
d=json.load(open(sys.argv[1]))
st=d['trajectory']['steps']
for x in st:
  if x.get('source')=='user':
    m=x.get('message'); print(m if isinstance(m,str) else json.dumps(m)); break
