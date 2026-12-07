import json,sys,hashlib,glob,re
FRSI='<FRSI>'
for t in sys.argv[1:]:
    shas={}
    for p in sorted(glob.glob(FRSI+'/data/traj/%s-*.json'%t)):
        d=json.load(open(p)); st=(d.get('trajectory') or {}).get('steps') or []
        if not st: continue
        m=st[0]['message']; m=m if isinstance(m,str) else json.dumps(m)
        # strip harness wrappers
        core=re.sub(r'<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>','',m,flags=re.S).replace('<USER_REQUEST>','').replace('</USER_REQUEST>','').strip()
        h=hashlib.sha256(core.encode()).hexdigest()[:8]
        shas.setdefault(h,[]).append(p.split('-')[-1][:-5])
        kw=re.findall(r'[^.\n]*(?:90%|90 percent|best (?:valid )?trial|leaderboard|relative to|partial credit|other models|scored)[^.\n]*',core,flags=re.I)
    print(t, {k:len(v) for k,v in shas.items()}, 'keyword hits:',kw[:3])
