import json,glob
F='<FRSI>'
s=open(F+'/site/data.js').read(); d=json.loads(s[s.index('{'):s.rindex('}')+1])
names={'anthropic/claude-opus-5-5':'Claude Opus 5.5','anthropic/claude-fable-5-2':'Claude Fable 5.2','openai/gpt-6.1-sol':'GPT-6.1 Sol','openai/gpt-6-astra':'GPT-6 Astra','gemini/gemini-4-carbon':'Gemini 4 Carbon','gemini/gemini-4-argon':'Gemini 4 Argon','fireworks/kimi-k3p1-pro':'Kimi K3.1 Pro','xai-public/grok-4.7':'Grok 4.7','meta-public/muse-wonder-1.0':'Muse Wonder 1.0'}
for t in d['tasks']:
    fs=glob.glob(F+'/data/tasks/'+t['id']+'-*.json')
    if t['id'] not in ['bfcl-harness','swe-bench-harness','webarena-verified-harness','cache-aware-replica-routing','adaptive-prefill-chunking','branch-sharing-generation']: continue
    r=json.load(open(fs[0]))
    ok=True
    for m in t['models']:
        site=sorted(round(x['reward'],9) for x in m['trials'])
        runs=sorted(round(x['reward'] or 0,9) for x in r['trials'] if names.get(x['model'])==m['model'])
        if site!=runs: ok=False; print(t['id'],m['model'],site,runs)
    print(t['id'],'consistent' if ok else 'INCONSISTENT', len(r['trials']))
