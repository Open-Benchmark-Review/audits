import json,sys,random,statistics as st,collections
rows=json.load(open(sys.argv[1]))
by=collections.defaultdict(list)
for x in rows: by[x['model']].append(x)
random.seed(2)
def pab(a,b,key,n=20000):
    gt=eq=0
    for _ in range(n):
        sa=st.mean(random.choice(by[a])[key] for _ in by[a]); sb=st.mean(random.choice(by[b])[key] for _ in by[b])
        gt+=sa>sb+1e-12; eq+=abs(sa-sb)<=1e-12
    return round(gt/n,3),round(eq/n,3)
for a,b in [('gpt-6-1-sol','claude-fable-5-2'),('gpt-6-astra','claude-opus-5-5'),('gpt-6-astra','gpt-6-2-astra'),('gpt-6-1-sol','claude-opus-5-5')]:
    print(a,'>',b,'reward',pab(a,b,'reward'),'task_reward',pab(a,b,'task_reward'))
# sol a2 (sandbox death) replaced by mean of others
sol=[x for x in by['gpt-6-1-sol']]
for key in ('reward','task_reward'):
    o=[x[key] for x in sol if x['att']!=2]; print('sol a2 replaced',key, round((sum(o)+st.mean(o))/8,3))
# fable a6 zero counterfactual
f=[x['task_reward'] for x in by['claude-fable-5-2'] if x['att']!=6]; print('fable excluding a6 task_reward',round(st.mean(f),3))
