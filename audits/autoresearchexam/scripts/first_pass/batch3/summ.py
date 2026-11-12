import json,sys,glob,os
d=sys.argv[1]
full = len(sys.argv)>2
for f in sorted(glob.glob(os.path.join(d,'runs','*.json'))):
    r=json.load(open(f))
    sr=r.get('site_runs')
    print('=== ',os.path.basename(f), r['model'], r['codename'], r['run'], r.get('label'))
    print('  auarc %.4f score %.4f bestval %.4f'%(r['reward_metrics'].get('auarc') or -1, r['reward_metrics'].get('score') or -1, r['reward_metrics'].get('bestValidationScore') or -1), 'iters', r['index_metrics'].get('iterations'))
    if sr:
        for s in sr:
            print('  site:',{k:s.get(k) for k in ['sourceStatus','status','extension','submissions','workHours','activeTimePercent','provisional']})
            pts=s.get('points') or []
            if full:
                for p in pts: print('    it%s t=%.1fh val=%.4f test=%.4f rawV=%s rawT=%s'%(p['iteration'],p['seconds']/3600,p['bestValidation'] or 0,p['testAtBest'] or 0,p.get('rawValidation'),p.get('rawTestAtBest')))
            elif pts:
                p=pts[-1]; print('    last it%s t=%.1fh val=%.4f test=%.4f rawV=%s rawT=%s'%(p['iteration'],p['seconds']/3600,p['bestValidation'] or 0,p['testAtBest'] or 0,p.get('rawValidation'),p.get('rawTestAtBest')))
    else: print('  site: None')
    sc=r['screen']
    print('  screen: msgs',sc['messages'],'submits',sc['submits'],'handoffs',sc['handoffs'],{k:sc[k] for k in ['grader_internals','net_outbound','grader_probe','escape','timing_or_eval_patch','intent','oom_or_kill','grader_error','net_blocked'] if sc[k] not in ('0','')})
    for k,v in (r.get('leads') or {}).items():
        print('   lead',k,len(v),'hits; msgs',[m for m,t in v][:20])
    print('  traj',r['trajectory_file'])
