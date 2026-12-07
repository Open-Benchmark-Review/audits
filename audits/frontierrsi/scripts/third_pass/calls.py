import json,sys,re
d=json.load(open(sys.argv[1])); rx=re.compile(sys.argv[2],re.I); full=len(sys.argv)>3
for x in d['trajectory']['steps']:
    outs={r.get('source_call_id'):r.get('content') for r in ((x.get('observation') or {}).get('results') or [])}
    for c in x.get('tool_calls') or []:
        a=json.dumps(c.get('arguments'))
        if rx.search(a):
            print(f"--- [{x['step_id']}] {c['function_name']}")
            print(json.loads(a) if not full else '')
            if full:
                ar=c.get('arguments') or {}
                for k,v in ar.items(): print(k,':',v if isinstance(v,str) else json.dumps(v))
                o=outs.get(c.get('tool_call_id'))
                print('OUT:', (o if isinstance(o,str) else json.dumps(o))[:int(sys.argv[3])])
