import json,sys,re
d=json.load(open(sys.argv[1])); rx=re.compile(sys.argv[2],re.I); n=int(sys.argv[3]); m=int(sys.argv[4]) if len(sys.argv)>4 else 400
for x in d['trajectory']['steps']:
    outs={r.get('source_call_id'):r.get('content') for r in ((x.get('observation') or {}).get('results') or [])}
    for c in x.get('tool_calls') or []:
        a=c.get('arguments') or {}
        s=a.get('command') or a.get('content') or json.dumps(a)
        if rx.search(json.dumps(a)):
            o=outs.get(c.get('tool_call_id')); o=o if isinstance(o,str) else json.dumps(o)
            print(f"--- [{x['step_id']}] {c['function_name']} {a.get('file_path','')}\n{s[:n]}\nOUT: {o[:m]}")
