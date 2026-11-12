import json,re,sys
web=sys.argv[1]; specs=sys.argv[2:]  # var:idx
def area(series):
    a=0;prev=0;h=0
    for t,v in series:
        t=min(t,86400); a+=h*(t-prev); prev=t; h=v
    a+=h*(86400-prev); return a/86400
for sp in specs:
    var,idx=sp.split(':'); idx=int(idx)
    fn='argon-live-data.js' if var=='ARGON_LIVE' else 'live-leaderboard.js'
    s=open(web+'/'+fn).read(); m=re.search('const '+var+'=',s); d,_=json.JSONDecoder().raw_decode(s[m.end():])
    pts=d['runs'][idx]['points']
    off=area([(p['seconds'],p['value']) for p in pts])
    b=0; orc=[]
    for p in pts: b=max(b,p['value']); orc.append((p['seconds'],b))
    print(var,idx,'official~%.4f oracle %.4f'%(off,area(orc)))
