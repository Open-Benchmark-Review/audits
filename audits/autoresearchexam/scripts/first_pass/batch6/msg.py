import json,sys
# usage: msg.py traj.json N[,M,...] [maxchars] ; N may be a-b range
f=sys.argv[1]; spec=sys.argv[2]; mx=int(sys.argv[3]) if len(sys.argv)>3 else 3000
d=json.load(open(f))
msgs=d['messages'] if isinstance(d,dict) else d
want=set()
for p in spec.split(','):
    if '-' in p:
        a,b=p.split('-'); want.update(range(int(a),int(b)+1))
    else: want.add(int(p))
for m in msgs:
    if m.get('sequence_number') in want:
        c=m.get('content')
        if not isinstance(c,str): c=json.dumps(c)
        extra={k:v for k,v in m.items() if k not in('content',)}
        print('=====',m.get('sequence_number'),json.dumps(extra)[:300])
        print(c[:mx])
