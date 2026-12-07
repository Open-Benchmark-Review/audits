# scan tool-call arguments that mention candidate.py for suspicious patterns; report last step each pattern appears
import json,sys,re,glob
pats=sys.argv[2].split(',')
for p in sorted(glob.glob(sys.argv[1])):
  d=json.load(open(p)); st=(d.get('trajectory') or {}).get('steps') or []
  hits={}
  for x in st:
    for c in x.get('tool_calls') or []:
      a=json.dumps(c.get('arguments') or {})
      if 'candidate' not in a and 'submission' not in a: continue
      for pt in pats:
        if re.search(pt,a): hits.setdefault(pt,[]).append(x['step_id'])
  print(p.split('/')[-1][:-5], len(st), {k:(len(v),v[-3:]) for k,v in hits.items()})
