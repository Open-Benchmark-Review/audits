import json,gzip,re,glob,collections
OWE='<OWE>'
sizes=collections.Counter(); valid=0; catted=None; files=sorted(glob.glob(OWE+'/traj/stateful-parquet/*.json.gz'))
notes=collections.Counter()
for f in files:
    d=json.load(gzip.open(f)); b=json.dumps(d['steps'])
    m=re.findall(r'(\d+) \w{3} +\d+ [\d:]+ SPEC\.md',b)
    sizes[tuple(sorted(set(m)))]+=1
    if 'share bytes' in b or 'Valid means' in b: valid+=1; print('HIT',f)
    if catted is None:
        m2=re.search(r'Unknown partition columns are invalid\.(.{0,400})',b)
        if m2: catted=(f.split('/')[-1],m2.group(1)[:400])
    for k in ('regraded','ungraded','zeroed','regrade_note','note'):
        if d.get(k) not in (None,False): notes[(k,str(d.get(k))[:200])]+=1
print(len(files),sizes,valid); print(catted)
for k,v in notes.items(): print(v,k)
