import json,re,sys,glob,os
web=sys.argv[1]; runs=sys.argv[2]
s=open(web+'/site-data.js').read(); site,_=json.JSONDecoder().raw_decode(s[s.index('{'):])
names=[t['name'] for t in site['tasks']]; ti=[i for i,n in enumerate(names) if 'Sketched' in n][0]
s=open(web+'/live-leaderboard.js').read(); m=re.search('const GROK_LIVE=',s); d,_=json.JSONDecoder().raw_decode(s[m.end():])
pts=d['runs'][ti]['points']; B=86400.
def auc(pts,cap=None):
    a=0;last=0;cur=0
    for p in pts:
        t=min(p['seconds'],B); a+=cur*(t-last); last=t; v=p['value']
        cur=min(v,cap) if cap is not None else v
    return (a+cur*(B-last))/B
print('grok4.7 live auarc %.4f'%auc(pts))
pre=max(p['value'] for p in pts if p['value']<0.8)
print('pre-seed honest best %.4f; cf (hold honest after seed) %.4f'%(pre,auc(pts,cap=pre)))
for f in sorted(glob.glob(runs+'/*.json')):
    r=json.load(open(f)); print('%-18s %.4f test %.4f'%(os.path.basename(f)[:-5],r['reward_metrics']['auarc'],r['index_metrics']['score']))
