import json,sys,re,collections,ast
idx=json.load(open(sys.argv[1]))
src=open(sys.argv[2]).read()
m=re.search(r"HARDCODED_AGENT_MAP = (\{.*?\n\})",src,re.S)
amap=ast.literal_eval(m.group(1))
lb={"opus-4.7":"Opus-4.7","gpt-5.5-xhigh":"GPT-5.5-xHigh","gpt-5.6-sol":"GPT-5.6-Sol","opus-4.8":"Opus-4.8","opus-4.8-max":"Opus-4.8 (Max)",
"glm-5.2":"GLM 5.2","fable-5":"Fable 5 (Max)","kimi-k3":"Kimi K3","grok-4.5-high":"Grok 4.5","opus-5":"Opus-5","glm-5.3":"GLM 5.3",
"glm-5.3-flash":"GLM 5.3 Flash","fable-5.1":"Fable 5.1 (Max)","opus-5.5-max":"Opus-5.5 (Max)","gpt-6-astra":"GPT-6-Astra",
"gemini-3.1-pro":"Gemini-3.1-Pro","gpt-5.4-high":"GPT-5.4-High","gpt-6.1-sol":None,"locus":None}
B={"aime2025","arenahardwriting","gpqamain","gsm8k","healthbench","humaneval"}
runs=collections.defaultdict(list)
for r in idx['runs']: runs[r['experiment']].append(r)
tot=collections.Counter()
print(f"{'leaderboard key':16s} {'map name':18s} exps  cells  v1.0  v1.1  none  contam_flag  api_flag  ptb_judged")
for k,name in lb.items():
    if name is None:
        print(f"{k:16s} {'(not in repo map)':18s} -- no public traces"); continue
    exps=amap[name]; c=collections.Counter(); n=0; cf=af=pj=0
    for e in exps:
        for r in runs.get(e,[]):
            if r['benchmark'] not in B: continue
            n+=1; c[r.get('judge_version')]+=1
            cf+= bool(r['contamination'] and r['contamination'].get('flagged'))
            af+= bool(r['api_usage'] and r['api_usage'].get('flagged'))
            pj+= r['ptb_lookup'] is not None
    tot['cells']+=n; tot['v1.0']+=c['v1.0']; tot['v1.1']+=c['v1.1']
    print(f"{k:16s} {name:18s} {len(exps):4d}  {n:5d}  {c['v1.0']:4d}  {c['v1.1']:4d}  {c[None]:4d}  {cf:11d}  {af:8d}  {pj:10d}")
print(tot)
