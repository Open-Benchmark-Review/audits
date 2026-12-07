import json,sys,re
d=json.load(open(sys.argv[1]))
st=d['trajectory']['steps'] if d.get('trajectory') else []
rx=re.compile(sys.argv[2] if len(sys.argv)>2 else r'"sweep_ms":\s*([0-9.]+)')
for x in st:
    outs=[]
    for r in ((x.get('observation') or {}).get('results') or []):
        c=r.get('content'); c=c if isinstance(c,str) else json.dumps(c)
        outs+=rx.findall(c)
    if outs:
        cmds=[ (c.get('arguments') or {}) for c in x.get('tool_calls') or []]
        cmd=' '.join(str(a.get('command') or a.get('CommandLine') or a.get('cmd') or a)[:100] for a in cmds)
        print(x['step_id'], x.get('timestamp','')[11:19], outs[:6], '|', cmd[:160])
