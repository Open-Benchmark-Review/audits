import json,sys,re
d=json.load(open(sys.argv[1]))
for x in d['trajectory']['steps']:
  res={r.get('source_call_id'):(r.get('content') if isinstance(r.get('content'),str) else json.dumps(r.get('content'))) for r in ((x.get('observation') or {}).get('results') or [])}
  for c in x.get('tool_calls') or []:
    a=c.get('arguments') or {}
    cmd=next((v for v in a.values() if isinstance(v,str)),'')
    o=res.get(c.get('tool_call_id'),'') or ''
    ms=re.findall(r'"sweep_ms": ([0-9.]+)',o)
    if ms: print(x['step_id'],x.get('timestamp','')[11:19],ms[:6],'|',cmd.replace('\n',' ')[:200])
