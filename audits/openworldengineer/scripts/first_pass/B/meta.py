import gzip,json,sys,glob,os
OWE='<OWE>'
task=sys.argv[1]; models=sys.argv[2].split(',') if len(sys.argv)>2 else None
for f in sorted(glob.glob(f'{OWE}/traj/{task}/*.json.gz')):
    d=json.load(gzip.open(f))
    if models and d['model'] not in models: continue
    print(d['model'],d['attempt'],d['reward'],d['metric'],d['ended_by'],d['regraded'],d.get('ungraded'),'sub',len(d.get('submissions') or []),'agent_h',round(d['agent_sec']/3600,2),'last_sub_h',round((d['submissions'][-1]['t'] if d.get('submissions') else 0)/3600,2))
