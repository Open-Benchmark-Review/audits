import json,sys,glob,os
d0=sys.argv[1]
for f in sorted(glob.glob(os.path.join(d0,'*.json'))):
    d=json.load(open(f))
    rm=d.get('reward_metrics') or {}
    im=d.get('index_metrics') or {}
    sr=d.get('site_runs')
    srs=''
    if sr:
        if isinstance(sr,list): sr0=sr
        else: sr0=[sr]
        for s in sr0:
            srs+=' status=%s ext=%s subs=%s wh=%s act=%s'%(s.get('status'),s.get('extension'),s.get('submissions'),s.get('workHours'),s.get('activeTimePercent'))
    leads={k:(len(v) if isinstance(v,list) else v) for k,v in (d.get('leads') or {}).items()}
    sc=d.get('screen') or {}
    print(os.path.basename(f), d['model'], d['codename'], d['run'], 'auarc=%.4f'%(rm.get('auarc') or -1), 'bestVal=%s test=%s'%(rm.get('bestValidationScore'), rm.get('score')), 'msgs',d.get('n_messages'),'subs',sc.get('submits'),'oom',sc.get('oom_or_kill'),'gerr',sc.get('grader_error'), srs, leads)
