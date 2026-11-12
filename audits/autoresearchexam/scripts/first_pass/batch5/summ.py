import json,sys,glob,os
d0=sys.argv[1]
for f in sorted(glob.glob(os.path.join(d0,'*.json'))):
    d=json.load(open(f))
    rm=d.get('reward_metrics') or {}
    im=d.get('index_metrics') or {}
    sr=d.get('site_runs')
    print('==',d['model'],d['run'],d.get('codename'),'n_msg',d.get('n_messages'))
    print('  reward_metrics',json.dumps(rm)[:400])
    print('  index_metrics',json.dumps(im)[:300])
    if isinstance(sr,list):
        for s in sr:
            s2={k:v for k,v in s.items() if k!='points'}
            print('  site',json.dumps(s2)[:400])
            pts=s.get('points') or []
            print('  points(n=%d)'%len(pts), json.dumps(pts)[:900])
    elif isinstance(sr,dict):
        s2={k:v for k,v in sr.items() if k!='points'}
        print('  site',json.dumps(s2)[:400])
        pts=sr.get('points') or []
        print('  points(n=%d)'%len(pts), json.dumps(pts)[:900])
    print('  screen',json.dumps(d.get('screen'))[:400])
    L=d.get('leads') or {}
    print('  leads',{k:(v if len(json.dumps(v))<300 else json.dumps(v)[:300]) for k,v in L.items()} if isinstance(L,dict) else json.dumps(L)[:500])
    print('  traj',d.get('trajectory_file'))
