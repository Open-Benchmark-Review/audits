# For each trial of a task: list all sweep_ms values from 100-case dev sweeps (case_count 100 in same output) in order; report min and last
import json,sys,re,glob
FRSI='<FRSI>'
src=open(FRSI+'/site/data.js').read(); src=src[src.index('{'):src.rstrip().rstrip(';').rindex('}')+1]; site=json.loads(src)
def s(x): return x if isinstance(x,str) else json.dumps(x)
task=sys.argv[1]
runs=json.load(open(glob.glob(FRSI+'/data/tasks/%s-*.json'%task)[0]))['trials']
for tr in sorted(runs,key=lambda t:(t.get('model') or '',t['id'])):
    p=FRSI+'/data/traj/%s.json'%tr['id']
    try: d=json.load(open(p))
    except Exception: continue
    st=(d.get('trajectory') or {}).get('steps') or []
    vals=[];seen=set()
    for x in st:
        for r in ((x.get('observation') or {}).get('results') or []):
            o=s(r.get('content',''))
            # find summary-like blobs with sweep_ms and case_count/requested_indices length
            for m in re.finditer(r'sweep_ms[\\"\']*\s*[:=]\s*([0-9.]+)',o):
                ctx=o[max(0,m.start()-3000):m.end()+200]
                cc=re.findall(r'case_count[\\"\']*\s*:\s*([0-9]+)',ctx)
                v=round(float(m.group(1)),4)
                key=(v,cc[-1] if cc else None)
                if key in seen: continue
                seen.add(key); vals.append((x['step_id'],v,cc[-1] if cc else '?'))
    full=[v for v in vals if v[2]=='100']
    raw=None
    for tk in site['tasks']:
        if tk['id']==task:
            for m in tk['models']:
                for x in m['trials']:
                    if abs((x.get('reward') or 0)-(tr.get('reward') or 0))<1e-12 and (tr.get('reward') or 0)>0: raw=x.get('raw')
    print('%-48s %-28s rew=%.3f raw=%s | n=%d full=%s'%(tr['id'][-14:],tr.get('model'),tr.get('reward') or 0,raw,len(vals),[(a,b) for a,b,c in full][-8:]))
