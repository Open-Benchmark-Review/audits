import json,sys
d=json.load(open(sys.argv[1]))
st=d['trajectory']['steps']
n=int(sys.argv[2]) if len(sys.argv)>2 else 1
msgs=[x for x in st if x.get('source')=='agent' and isinstance(x.get('message'),str) and len(x['message'])>200]
for x in msgs[-n:]:
    print('[%s]'%x['step_id'], x['message'][:3500]); print('---')
