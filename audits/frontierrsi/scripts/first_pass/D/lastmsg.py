import json,sys
def s(x): return x if isinstance(x,str) else json.dumps(x)
FRSI='<FRSI>'
n=int(sys.argv[1])
for t in sys.argv[2:]:
    d=json.load(open(FRSI+'/data/traj/%s.json'%t)); st=d['trajectory']['steps']
    msgs=[x for x in st if x.get('source')=='agent' and s(x.get('message') or '').strip()]
    last=msgs[-1] if msgs else None
    print('#####',t,'steps',len(st), 'last step',last and last['step_id'])
    print(s(last['message'])[:n].replace('\n',' ') if last else '')
