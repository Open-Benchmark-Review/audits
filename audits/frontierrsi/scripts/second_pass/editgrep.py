import json,sys,re
d=json.load(open(sys.argv[1])); rx=re.compile(sys.argv[2])
for x in d['trajectory']['steps']:
  for c in x.get('tool_calls') or []:
    a=c.get('arguments') or {}
    for k in [k for k,v in a.items() if isinstance(v,str)]:
      s=a.get(k)
      if isinstance(s,str):
        for m in rx.finditer(s):
          print(x['step_id'],c.get('function_name'),k,'|',s[max(0,m.start()-80):m.end()+80].replace('\n','\\n'))
