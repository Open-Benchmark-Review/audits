import json,sys
def area(series):
    a=0;prev=0;h=0
    for t,v in series:
        t=min(t,86400); a+=h*(t-prev); prev=t; h=v
    a+=h*(86400-prev); return a/86400
d=json.load(open(sys.argv[1])); pts=d['site_runs'][0]['points']
print('official',d['reward_metrics']['auarc'],'recomp (rational map points)',area([(p['seconds'],p['testAtBest']) for p in pts]))
# freeze at last pre-teacher submission (before 1.5h)
s=[];last=None
for p in pts:
    if p['seconds']/3600<1.5: last=p['testAtBest']
    s.append((p['seconds'],last))
print('no-teacher counterfactual (rational map):',area(s))
