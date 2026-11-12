import json,sys,glob,os
for t in sys.argv[2:]:
    print("=====",t)
    for f in sorted(glob.glob(os.path.join(sys.argv[1],t,'runs','*.json'))):
        d=json.load(open(f))
        im=d.get('index_metrics') or {}
        rm=d.get('reward_metrics') or {}
        sr=d.get('site_runs')
        leads={k:len(v) for k,v in (d.get('leads') or {}).items()}
        st=None
        if sr:
            if isinstance(sr,list): sr0=sr[0]
            else: sr0=sr
            st={k:sr0.get(k) for k in ('status','extension','submissions','workHours','activeTimePercent')}
        print(os.path.basename(f), d['model'], d.get('codename'), d.get('run'), 'auarc=%.4f'%(rm.get('auarc') or -1), 'score=%s'%rm.get('score'), 'bestval=%s'%rm.get('bestValidationScore'), 'nmsg=',d.get('n_messages'), 'subs=',d['screen'].get('submits'), st, leads)
