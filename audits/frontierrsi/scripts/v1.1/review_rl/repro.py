import json,sys
sys.path.insert(0,sys.argv[3])
from load import load
d=load(sys.argv[1])
rows=[json.loads(l) for l in open(sys.argv[2]) if l.strip()]
MAP={'Claude Opus 5.5':'anthropic/claude-opus-5-5','Claude Fable 5.2':'anthropic/claude-fable-5-2','Kimi K3.1 Pro':'fireworks/kimi-k3p1-pro','Gemini 4 Argon':'gemini/gemini-4-argon','Gemini 4 Carbon':'gemini/gemini-4-carbon','Gemini 4 Neon':'gemini/gemini-4-neon','Muse Wonder 1.0':'meta-public/muse-wonder-1.0','GPT-6 Astra':'openai/gpt-6-astra','GPT-6.1 Sol':'openai/gpt-6.1-sol','GPT-6.2 Astra':'openai/gpt-6.2-astra','GPT-6.2 Sol':'openai/gpt-6.2-sol','Inkling 2 Small':'tinker/thinkingmachines/inkling-2-small','Grok 4.7':'xai-public/grok-4.7'}
out={}
for t in d['tasks']:
    if '-rl-' not in t['id']: continue
    tid=t['id']; a=t['anchor_raw']; N=300
    tr=sorted([r['trial'] for r in rows if r['type']=='trial' and r['trial']['task_id'].startswith(tid+'-fix')], key=lambda x:int(x['id'].rsplit('-',1)[1]))
    bad=0; allt=[]
    for m in t['models']:
        ids=[x for x in tr if x['model']==MAP[m['model']] ]
        assert len(ids)==4,(m['model'],len(ids))
        for x,y in zip(ids,m['trials']):
            r=max(0,min(1,(y['raw']-0.9*a)/(0.1*a)))
            if abs(r-y['reward'])>1e-6 or abs((x['reward'] or 0)-y['reward'])>1e-6: bad+=1; print('MISMATCH',tid,m['model'],x['id'],y,r,x['reward'])
            allt.append((y['raw'],m['model'],x['id'].rsplit('-',1)[1],y['reward']))
        avg=sum(y['reward'] for y in m['trials'])/4
        if abs(avg-m['avg'])>1e-9: print('AVG MISMATCH',m['model'])
    allt.sort(reverse=True)
    print('==',tid,'anchor',a,'nop',t['nop']['raw'],'window raw',round(0.1*a,4),'= projects (of 300, mean of 2 runs)',round(0.1*a*300,1),'mismatches',bad)
    for x in allt[:8]: print('  ',x)
    # leaderboard rank
    ms=sorted(((m['avg'],m['model']) for m in t['models']),reverse=True)
    print('  task avgs:',[(round(a_,3),n) for a_,n in ms[:6]])
