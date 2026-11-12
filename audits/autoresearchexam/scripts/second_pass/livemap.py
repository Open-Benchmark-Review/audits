import json,re,glob,sys
web,wsdir=sys.argv[1:3]
want=sys.argv[3:]
files={'argon':('argon-live-data.js','ARGON_LIVE'),'grok-4-7':('live-leaderboard.js','GROK_LIVE'),'opus-5-5':('live-leaderboard.js','OPUS_LIVE')}
for mk,(fn,var) in files.items():
    s=open(web+'/'+fn).read(); m=re.search('const '+var+'=',s); d,_=json.JSONDecoder().raw_decode(s[m.end():])
    finals=[r['points'][-1]['value'] if r['points'] else None for r in d['runs']]
    for f in sorted(glob.glob(wsdir+'/*/runs/'+mk+'.json')):
        r=json.load(open(f)); t=r['task']
        if want and t not in want: continue
        sc=r['reward_metrics'].get('score')
        idx=[i for i,v in enumerate(finals) if v is not None and sc is not None and abs(v-sc)<1e-6]
        print(mk,t,'score',sc,'auarc',r['reward_metrics'].get('auarc'),'idx',idx)
        for i in idx:
            print('   ',' '.join('%.2fh:%.4f'%(p['seconds']/3600,p['value']) for p in d['runs'][i]['points']))
