"""grep tool-call arguments (commands) only, for a regex"""
import json,re,sys,os
rx=re.compile(sys.argv[1],re.I)
for p in sys.argv[2:]:
    try: d=json.load(open(p))
    except Exception: continue
    name=os.path.basename(p).replace('.json',''); short=name.split('-qwen')[0][3:]+':'+name.rsplit('-',1)[1]
    for x in (d.get('trajectory') or {}).get('steps') or []:
        outs={r.get('source_call_id'): r.get('content') for r in ((x.get('observation') or {}).get('results') or [])}
        for c in x.get('tool_calls') or []:
            a=json.dumps(c.get('arguments'))
            m=rx.search(a)
            if m:
                o=outs.get(c.get('tool_call_id'))
                o=o if isinstance(o,str) else json.dumps(o)
                print(f"{short} [{x['step_id']}] {a[max(0,m.start()-120):m.end()+120]!r} -> {(o or '')[:200]!r}")
