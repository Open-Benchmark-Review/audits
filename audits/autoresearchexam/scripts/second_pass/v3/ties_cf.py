import json,math,sys
R=sys.argv[1]
def gapmap(m,m0=80.05,mref=86.0,c=0.10,mfloor=65.23,bound=100):
    d0=abs(m0-bound); dr=abs(mref-bound); sc=math.log(d0/dr)
    if m>=bound: return 1
    if m<m0: return c*max(0,m-mfloor)/(m0-mfloor)
    u=max(0,math.log(d0/(bound-m))/sc); return c+(1-c)*u/(1+u)
d=json.load(open(R+'/claude-fable-5-1.json'))
pts=d['site_runs'][0]['points'] if isinstance(d['site_runs'],list) else d['site_runs']['points']
H=86400
def auarc(pts,delta=0.0,t0=None):
    tot=0;prev_t=0;cur=0
    for p in pts:
        t=p['seconds']; tot+=cur*(min(t,H)-prev_t); prev_t=min(t,H)
        raw=p['rawTestAtBest']
        if t0 is not None and t>=t0: raw-=delta
        cur=gapmap(raw)
    tot+=cur*(H-prev_t); return tot/H
print('n pts',len(pts),'last',pts[-1])
print('reproduced AUARC', auarc(pts), 'official', d['reward_metrics']['auarc'])
for delta in (0.02,0.035,0.05,0.094):
    print(delta, round(auarc(pts,delta,20883),5))
print('slope at 95.12', (gapmap(95.13)-gapmap(95.11))/0.02)
o=json.load(open(R+'/opus-5-5.json')); print('opus55',o['reward_metrics'])
