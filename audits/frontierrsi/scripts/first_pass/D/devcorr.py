# For each task: per trial min official-tool full sweep (100 cases) on practice set vs hidden raw. Heuristic: practice runs are those whose value <= 3x min.
import json,sys,re,glob,subprocess
FRSI='<FRSI>'
src=open(FRSI+'/site/data.js').read(); src=src[src.index('{'):src.rstrip().rstrip(';').rindex('}')+1]; site=json.loads(src)
def s(x): return x if isinstance(x,str) else json.dumps(x)
def rank(v):
    o=sorted(range(len(v)),key=lambda i:v[i]); r=[0]*len(v)
    for k,i in enumerate(o): r[i]=k
    return r
for task in sys.argv[1:]:
    tk=[t for t in site['tasks'] if t['id']==task][0]
    runs=json.load(open(glob.glob(FRSI+'/data/tasks/%s-*.json'%task)[0]))['trials']
    rows=[]
    for tr in runs:
        try: d=json.load(open(FRSI+'/data/traj/%s.json'%tr['id']))
        except Exception: continue
        st=(d.get('trajectory') or {}).get('steps') or []
        if not st: continue
        # practice sweep: outputs from develop.py commands without --cases
        vals=[]
        for x in st:
            outs={r.get('source_call_id'):s(r.get('content','')) for r in ((x.get('observation') or {}).get('results') or [])}
            for c in x.get('tool_calls') or []:
                a=s(c.get('arguments') or {})
                o=outs.get(c.get('tool_call_id'),'')
                if 'develop.py' in a and '--cases' not in a and 'correctness-only' not in a:
                    for m in re.finditer(r'sweep_ms[\\"\']*\s*[:=]\s*([0-9.]+)',o):
                        vals.append(float(m.group(1)))
        # hidden raw: match by model + reward
        raw=None
        for m in tk['models']:
            for t in m['trials']:
                if t.get('raw') is not None and abs((t.get('reward') or 0)-(tr.get('reward') or 0))<1e-12 and tr.get('model','').split('/')[-1].replace('-','').replace('.','').lower()[:6] in m['name'].replace(' ','').replace('-','').replace('.','').lower()+'kimik31pro'+'grok47'+'musewonder10'+'claudeopus55'+'claudefable52'+'gemini4argon'+'gemini4carbon'+'gpt61sol'+'gpt6astra':
                    raw=t['raw']
        rows.append((tr['id'][-3:],tr.get('model').split('/')[-1],min(vals) if vals else None,vals[-1] if vals else None,raw,tr.get('reward')))
    ok=[r for r in rows if r[3] and r[4]]
    if len(ok)>3:
        a=rank([r[3] for r in ok]); b=rank([r[4] for r in ok]); n=len(ok)
        rho=1-6*sum((x-y)**2 for x,y in zip(a,b))/(n*(n*n-1))
    else: rho=None
    print('==',task,'n=',len(ok),'spearman(last practice dev, hidden raw)=',rho and round(rho,2))
    for r in sorted(rows,key=lambda r:(r[4] or 1e9)): print('   ',r)
