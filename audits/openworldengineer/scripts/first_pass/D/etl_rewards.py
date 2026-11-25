import json,math,statistics as st,sys,collections
idx=json.load(open(sys.argv[1]))
tr=idx['tasks']['streaming-etl-payments']['trials']
def step_from_reward(r):
    if r is None or r<=0: return None
    if r>=1: return '>=23'
    p=1-math.exp(-r*math.log(20))
    kp1=p*25
    return round(kp1)-1, kp1
by=collections.defaultdict(list)
levels=collections.Counter()
for x in tr:
    r=x['reward']; s=step_from_reward(r)
    if s is None: tr_=0.0; k=None
    elif s=='>=23': tr_=1.0; k=23
    else:
        k,kp1=s; assert abs(kp1-round(kp1))<0.02,(r,kp1); tr_=min(1.0,(k+1)/20)
    levels[(k,round(r or 0,4),tr_)]+=1
    by[x['model']].append((x['attempt'],r or 0.0,tr_,k))
for k,v in sorted(levels.items(),key=lambda z:(-1 if z[0][0] is None else z[0][0])): print('step',k[0],'reward',k[1],'task_reward',k[2],'n',v)
rows=[]
for m,v in by.items():
    rows.append((st.mean(a[1] for a in v),st.mean(a[2] for a in v),m,sorted(v)))
print('\nmodel  leaderboard_reward_mean (rank) | task_reward_mean (rank)')
r1=sorted(rows,key=lambda z:-z[0]); r2=sorted(rows,key=lambda z:-z[1])
rank2={z[2]:i+1 for i,z in enumerate(r2)}
for i,z in enumerate(r1):
    print(f"{z[2]:20} {z[0]:.3f} ({i+1}) | {z[1]:.3f} ({rank2[z[2]]})  steps={[a[3] for a in z[3]]}")
