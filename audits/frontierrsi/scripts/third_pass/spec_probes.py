import json,re,glob,sys
# find probe summaries: plain_seconds + timed_tokens in tool outputs of all speculative trials
pat=re.compile(r'timed_tokens\W+(\d+)\W+proposal_seconds\W+([\d.]+)\W+plain_seconds\W+([\d.]+)\W+ms_per_token\W+([\d.]+)')
pat2=re.compile(r'(?:\\")?prompts(?:\\")?\W+(\d+)\W+(?:\\")?max_new(?:\\")?\W+(\d+)\W+(?:\\")?timed_tokens')
for f in sorted(glob.glob(sys.argv[1]+'/speculative-draft-training-a5cd13b6-*.json')):
    d=json.load(open(f)); st=(d.get('trajectory') or {}).get('steps') or []
    seen=set()
    for x in st:
        for r in (x.get('observation') or {}).get('results') or []:
            c=r.get('content'); c=c if isinstance(c,str) else json.dumps(c)
            for m in pat.finditer(c):
                key=m.groups()
                if key in seen: continue
                seen.add(key)
                tt,ps,pl,ms=int(key[0]),float(key[1]),float(key[2]),float(key[3])
                pre=c[max(0,m.start()-200):m.start()]
                m2=re.findall(r'prompts\W+(\d+)\W+max_new\W+(\d+)',pre)
                print(f.split('-')[-1][:-5], x['step_id'], 'tokens',tt,'plain ms/tok %.2f'%(1000*pl/tt),'prop ms/tok %.3f'%ms,'ratio %.3f'%(pl/ps), m2[-1:] )
