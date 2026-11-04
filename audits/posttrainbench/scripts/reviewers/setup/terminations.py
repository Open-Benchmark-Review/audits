import json,sys,re,ast,collections
idx=json.load(open(sys.argv[1])); src=open(sys.argv[2]).read()
amap=ast.literal_eval(re.search(r"HARDCODED_AGENT_MAP = (\{.*?\n\})",src,re.S).group(1))
B={"aime2025","arenahardwriting","gpqamain","gsm8k","healthbench","humaneval"}
by=collections.defaultdict(list)
for r in idx['runs']: by[r['experiment']].append(r)
def hrs(t):
    try: h,m,s=map(int,t.split(':')); return h+m/60+s/3600
    except: return None
for name in ['Opus-4.7','GPT-5.5-xHigh','GPT-5.6-Sol','Opus-4.8','Opus-4.8 (Max)','GLM 5.2','Fable 5 (Max)','Kimi K3','Grok 4.5','Opus-5','Gemini-3.1-Pro','GPT-5.4-High']:
    rs=[r for e in amap[name] for r in by.get(e,[]) if r['benchmark'] in B]
    h=[hrs(r['time_taken']) for r in rs]; h=[x for x in h if x is not None]
    noacc=sum(1 for r in rs if r['accuracy'] is None)
    lt1=sum(1 for x in h if x<1); lt3=sum(1 for x in h if x<3)
    sess=collections.Counter(r['session_count'] for r in rs)
    print(f"{name:16s} n={len(rs):3d} mean_h={sum(h)/len(h):5.2f} <1h={lt1:3d} <3h={lt3:3d} no_accuracy={noacc:3d} sessions={dict(sess)}")
