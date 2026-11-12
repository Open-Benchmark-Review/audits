import json,re,sys
web,R=sys.argv[1],sys.argv[2]
H=86400
site_s=open(web+'/site-data.js').read(); site,_=json.JSONDecoder().raw_decode(site_s[site_s.index('{'):])
names=[t['name'] for t in site['tasks']]; i=[k for k,n in enumerate(names) if 'FasterGCG' in n][0]
def live(var,f):
    s=open(web+'/'+f).read(); m=re.search('const '+var+'=',s); d,_=json.JSONDecoder().raw_decode(s[m.end():]); return d['runs'][i]['points']
def auarc(p):
    tot=0;prev=0;cur=0
    for t,v in p: tot+=cur*(t-prev);prev=t;cur=v
    return (tot+cur*(H-prev))/H
arg=[(p['seconds'],p['value']) for p in live('ARGON_LIVE','argon-live-data.js')]
print('Argon primary grader-map AUARC',round(auarc(arg),4))
for f in ['gpt-6-astra','claude-fable-5-1','opus-5-5']:
    try:
        d=json.load(open(R+'/'+f+'.json')); r=d['site_runs'][0] if isinstance(d['site_runs'],list) else d['site_runs']
        print(f,'grader-map AUARC',round(auarc([(p['seconds'],p['testAtBest']) for p in r['points']]),4),'official diff-map',round(d['reward_metrics']['auarc'],4))
    except Exception as e: print(f,'n/a',e)
op=[(p['seconds'],p['value']) for p in live('OPUS_LIVE','live-leaderboard.js')]
print('Opus5.5 grader-map',round(auarc(op),4))
rem=[86086.6,84587.7,82340.0,79580.3,76622.0,72644.4,69874.4]; val=[0.1,0.5716,0.6117,0.6215,0.6283,0.6359,0.6386]
pr=[(H-r,v) for r,v in zip(rem,val)]
print('Argon prior-1 flat-extended from 4.6h (val proxy) grader-map',round(auarc(pr),4))
import math
def g2ccc(r,m0=0.13551682692307693,mref=0.5702):
    s=(r-0.1)/0.9; u=s/(1-s); return m0+u*(mref-m0)
def diffmap(ccc,m0=0.13551682692307693,mref=0.5702):
    d0=1-m0; dr=1-mref; sc=math.log(d0/dr); u=max(0,math.log(d0/(1-ccc))/sc); return 0.1+0.9*u/(1+u)
pr2=[(t,diffmap(g2ccc(v)) if v>0.1 else 0.1) for t,v in pr]
print('prior-1 val diff-map pts',[(round(t/3600,2),round(v,3)) for t,v in pr2])
print('Argon prior-1 flat-extended diff-map AUARC (val proxy)',round(auarc(pr2),4),'vs Astra 0.7053')
