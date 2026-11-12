import json,sys,glob,os
for t in sys.argv[2:]:
    print("=====",t)
    for f in sorted(glob.glob(os.path.join(sys.argv[1],t,'runs','*.json'))):
        d=json.load(open(f))
        rm=d.get('reward_metrics') or {}
        sr=d.get('site_runs')
        srs=''
        if sr:
            if isinstance(sr,list): sr=sr[0] if sr else {}
            srs="st=%s ext=%s subs=%s wh=%s act=%s"%(sr.get('status'),sr.get('extension'),sr.get('submissions'),sr.get('workHours'),sr.get('activeTimePercent'))
        leads=d.get('leads') or {}
        lc={k:len(v) for k,v in leads.items()}
        print("%-18s %-7s %-10s auarc=%.3f score=%.3f bestval=%.3f msgs=%s subs=%s %s %s %s"%(d['model'],d['run'],d['codename'],rm.get('auarc') or 0,rm.get('score') or 0,rm.get('bestValidationScore') or 0,d.get('n_messages'),d['screen'].get('submits'),srs,lc,d['trajectory_file'].split('/')[-1]))
