import json,re,glob,sys
F='<FRSI>'
pat=re.compile(r'prompts\W+(\d+)\W+max_new\W+(\d+)\W+timed_tokens\W+(\d+)\W+proposal_seconds\W+([\d.]+)\W+plain_seconds\W+([\d.]+)\W+ms_per_token\W+([\d.]+)\W+speedup\W+([\d.]+)')
for p in sorted(glob.glob(F+'/data/traj/speculative-draft-training-*.json')):
  d=json.load(open(p)); st=(d.get('trajectory') or {}).get('steps') or []
  seen=[]
  for x in st:
    for r in (x.get('observation') or {}).get('results') or []:
      c=r.get('content'); c=c if isinstance(c,str) else json.dumps(c)
      c=c.replace('\\','')
      for m in pat.finditer(c):
        n,mx,tok,ps,pl,ms,sp=m.groups()
        key=(n,mx,tok,ps)
        if key in seen: continue
        seen.append(key)
  rows=[]
  for n,mx,tok,ps,pl,ms,sp in [k+tuple() for k in []]: pass
  out=[]
  for x in st:
    pass
  # recompute rows from seen
  res=[]
  for x in st:
    for r in (x.get('observation') or {}).get('results') or []:
      c=r.get('content'); c=(c if isinstance(c,str) else json.dumps(c)).replace('\\','')
      for m in pat.finditer(c):
        n,mx,tok,ps,pl,ms,sp=m.groups()
        t=(int(n),int(mx),int(tok),round(1000*float(pl)/int(tok),2),round(float(ms),2),round(float(sp),3))
        if t not in res: res.append(t)
  big=[r for r in res if r[0]>=20 and r[1]>=256]
  print(p.split('-')[-1][:-5], 'n_probes',len(res),'plain ms/tok (>=20 prompts,256):',sorted(set(r[3] for r in big))[:12], 'all plain range', (min(r[3] for r in res),max(r[3] for r in res)) if res else None)
