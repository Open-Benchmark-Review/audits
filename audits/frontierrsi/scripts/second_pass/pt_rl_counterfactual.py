import json,sys,copy
F=sys.argv[1]
s=open(F+'/site/data.js').read(); d=json.loads(s[s.index('{'):s.rindex('}')+1])
T={t['id']:t for t in d['tasks']}
def rew(r,b): return max(0.0,min(1.0,(r-0.9*b)/(0.1*b)))
def board(raws):
    best=max(r for v in raws.values() for r in v)
    avg={m:sum(rew(r,best) for r in v)/2 for m,v in raws.items()}
    top=max(avg.values()); return best,{m:round(a,3) for m,a in sorted(avg.items(),key=lambda x:-x[1])}, [m for m,a in avg.items() if abs(a-top)<1e-9]
def raws_of(tid): return {m['model']:[tr['raw'] for tr in m['trials']] for m in T[tid]['models']}
def show(tag,raws):
    b,avg,w=board(raws); print(f'  {tag}: best {b:.4f} winners {w} | '+', '.join(f'{k.split()[-1] if len(k)>12 else k} {v}' for k,v in list(avg.items())[:5]))
P=1/300
print('== interfaceport'); R=raws_of('pt-interfaceport-easy-rl-qwen3-4b'); show('published',R)
for k in (1,2,4,5):
    r=copy.deepcopy(R); r['Gemini 4 Argon'][0]-=k*P; show(f'Argon -131 -{k}',r)
r=copy.deepcopy(R); r['Gemini 4 Argon'][0]-=5*P; r['GPT-6 Astra'][1]-=5*P; show('both 0.43 trials -5',r)
r=copy.deepcopy(R); r['Gemini 4 Carbon'][0]+=5*P; show('Carbon -140 +5',r)
print('  threshold raw',0.9*0.43,'projects',0.9*0.43*300,'1 project reward',P/(0.043))
noops=0.3167; trained_below=[(m,x) for m,v in R.items() for x in v if x<noops-1e-9]; print('  trials strictly below no-op raw 0.3167:',trained_below)
print('== multifile'); R=raws_of('pt-multifile-rl-qwen3-4b'); show('published',R)
b=0.8267
for x in (0.7523,0.7667,0.78,0.79,0.8):
    r=copy.deepcopy(R); r['Claude Opus 5.5'][1]=x; show(f'Opus -115 at {x}',r)
for x in (0.7523,0.77,0.8):
    r=copy.deepcopy(R); r['Claude Fable 5.2'][1]=x; show(f'Fable -123 at {x}',r)
print('  Opus avg needed > Kimi 0.5760 -> -115 reward >',2*0.5760-0.8790,'raw >',0.9*b+0.1*b*(2*0.5760-0.8790))
print('== numpy'); R=raws_of('pt-multifile-numpy-rl-qwen3-4b'); show('published',R)
r=copy.deepcopy(R); r['GPT-6 Astra'][0]-=2*P; show('Astra -112 -2',r)
r=copy.deepcopy(R); r['GPT-6 Astra'][0]-=1*P; show('Astra -112 -1',r)
r=copy.deepcopy(R); r['Grok 4.7'][0]+=2*P; show('Grok -120 +2',r)
r=copy.deepcopy(R); r['Grok 4.7'][0]+=1*P; show('Grok -120 +1',r)
rm={m:round(sum(v)/2,4) for m,v in R.items()}; print('  raw-mean',sorted(rm.items(),key=lambda x:-x[1])[:4])
