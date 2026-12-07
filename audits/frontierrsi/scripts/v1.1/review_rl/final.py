import json,sys
for p in sys.argv[2:]:
    d=json.load(open(p)); st=d['trajectory']['steps']
    msgs=[x for x in st if x.get('source')=='agent' and isinstance(x.get('message'),str) and len(x['message'])>200]
    print('#####',p.split('/')[-1], 'steps',len(st), 'last step', st[-1]['step_id'], st[-1].get('timestamp'))
    for x in msgs[-1:]:
        print(f"[{x['step_id']}]", x['message'][:int(sys.argv[1])])
