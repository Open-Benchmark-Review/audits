import json,sys
d=json.load(open(sys.argv[1]))
st=d['trajectory']['steps']
m=st[0]['message']
print(m if isinstance(m,str) else json.dumps(m))
