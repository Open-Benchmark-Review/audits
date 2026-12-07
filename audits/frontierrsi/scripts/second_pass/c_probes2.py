import json,re,sys,glob,collections
F='<FRSI>'
pref=sys.argv[1]; sha=sys.argv[2] if len(sys.argv)>2 else None
seen={}
for fn in sorted(glob.glob(F+'/data/traj/'+pref+'*.json')):
    tid=fn.split('/')[-1][:-5].split('-')[-1]
    d=json.load(open(fn))
    t=d.get('trajectory') or {}; st=t.get('steps') or []
    for s in st:
        for r in (s.get('observation') or {}).get('results') or []:
            c=r.get('content'); c=c if isinstance(c,str) else json.dumps(c)
            for m in re.finditer(r'artifact_sha256["\']?\s*[:=]\s*["\']?([0-9a-f]{64})',c):
                w=c[max(0,m.start()-200):m.start()+3000]
                g=lambda k: (re.search(k+r'["\']?\s*[:=]\s*["\']?([\w\-\.]+)',w) or [None,None])[1]
                a=m.group(1)[:12]
                if sha and a!=sha: continue
                key=(g('request_id'),)
                if key[0] in seen: continue
                seen[key[0]]=1
                print(tid,a,g('case_id'),g('seed'),g('success'),g('episode_status'),'in',g('input_tokens'),'out',g('output_tokens'),'calls',g('model_calls'),'req',(g('request_id') or '')[:8],'fp',(g('fingerprint') or '')[:8])
