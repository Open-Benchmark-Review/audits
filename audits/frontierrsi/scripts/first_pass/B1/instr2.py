import json,sys,re,hashlib,glob
F='<FRSI>'
task,title=sys.argv[1],sys.argv[2]
for p in sorted(glob.glob(F+f'/data/traj/{task}-*.json')):
  d=json.load(open(p)); st=(d.get('trajectory') or {}).get('steps') or []
  m=None
  for x in st[:12]:
    mm=x.get('message'); mm=mm if isinstance(mm,str) else json.dumps(mm)
    if title in mm: m=mm;break
  if m is None: print(p.split('-')[-1][:-5],'NO INSTR'); continue
  m=m[m.index(title):]; m=re.sub(r'</?USER_REQUEST>','',m).split('<ADDITIONAL_METADATA>')[0].strip()
  print(p.split('-')[-1][:-5], hashlib.md5(m.encode()).hexdigest()[:8], len(m))
