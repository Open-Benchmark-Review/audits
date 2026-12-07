import json,sys,re
d=json.load(open(sys.argv[1])); rx=re.compile(sys.argv[2])
for x in d['trajectory']['steps']:
    for c in x.get('tool_calls') or []:
        a=json.dumps(c.get('arguments'))
        for m in rx.finditer(a):
            print(f"[{x['step_id']}] {c.get('function_name')}: ...{a[max(0,m.start()-120):m.end()+120]}...")
