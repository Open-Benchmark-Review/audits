import json,sys,re,glob
for p in sorted(glob.glob(sys.argv[1])):
  d=json.load(open(p)); st=(d.get('trajectory') or {}).get('steps') or []
  hits=[]
  for x in st:
    for c in x.get('tool_calls') or []:
      a=json.dumps(c.get('arguments') or {})
      if re.search(sys.argv[2],a) and re.search(sys.argv[3],a): hits.append(x['step_id'])
  print(p.split('/')[-1][:-5], hits[-6:])
