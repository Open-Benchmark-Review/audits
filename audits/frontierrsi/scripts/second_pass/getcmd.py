import json,sys
d=json.load(open(sys.argv[1])); n=int(sys.argv[2])
for x in d['trajectory']['steps']:
  if x['step_id']==n:
    for c in x.get('tool_calls') or []:
      a=c.get('arguments') or {}
      print(a.get('CommandLine') or a.get('Content') or a.get('command') or a.get('content') or json.dumps(a))
