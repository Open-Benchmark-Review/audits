import json,glob
FRSI='<FRSI>'
src=open(FRSI+'/site/data.js').read(); src=src[src.index('{'):src.rstrip().rstrip(';').rindex('}')+1]; SITE=json.loads(src)
NAMES={'anthropic/claude-opus-5-5':'Claude Opus 5.5','anthropic/claude-fable-5-2':'Claude Fable 5.2','gemini/gemini-4-carbon':'Gemini 4 Carbon','gemini/gemini-4-argon':'Gemini 4 Argon','openai/gpt-6.1-sol':'GPT-6.1 Sol','openai/gpt-6-astra':'GPT-6 Astra','meta-public/muse-wonder-1.0':'Muse Wonder 1.0','xai-public/grok-4.7':'Grok 4.7','fireworks/kimi-k3p1-pro':'Kimi K3.1 Pro'}
def trials(task):
    tk=[t for t in SITE['tasks'] if t['id']==task][0]
    runs=json.load(open(glob.glob(FRSI+'/data/tasks/%s-*.json'%task)[0]))['trials']
    out=[]
    for m in tk['models']:
        mine=sorted([r for r in runs if NAMES.get(r['model'])==m['model']],key=lambda r:int(r['id'].split('-')[-1]))
        assert len(mine)==len(m['trials']),(task,m['model'])
        ts=list(m['trials'])
        if len(ts)==2 and abs((mine[0].get('reward') or 0)-(ts[0].get('reward') or 0))>1e-9: ts=ts[::-1]
        for r,t in zip(mine,ts):
            assert abs((r.get('reward') or 0)-(t.get('reward') or 0))<1e-9,(r['id'],r.get('reward'),t)
            out.append(dict(id=r['id'],model=m['model'],reward=t['reward'],raw=t['raw'],status=t['status'],env=r.get('environment'),vdur=(r.get('phase_timing') or {}).get('verifier',{}).get('duration_sec'),hours=((r.get('phase_timing') or {}).get('agent_execution',{}).get('duration_sec') or 0)/3600))
    return tk,out
if __name__=='__main__':
    import sys
    for task in sys.argv[1:]:
        tk,o=trials(task)
        print('==',task,'best',tk['best_raw'])
        for x in sorted(o,key=lambda x:(x['raw'] is None, x['raw'] or 0)):
            print('   %-45s %-16s rew=%.3f raw=%s env=%s vdur=%s h=%.2f'%(x['id'],x['model'],x['reward'],x['raw'] and round(x['raw'],4),x['env'],x['vdur'],x['hours']))
