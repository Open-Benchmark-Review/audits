import gzip,json,sys,glob,os
t=sys.argv[1]; OWE=sys.argv[2]
for f in sorted(glob.glob(f'{OWE}/traj/{t}/*.json.gz')):
    d=json.load(gzip.open(f))
    m=d.get('metric') or {}
    print(f"{d['model']:20} a{d['attempt']} r={d['reward'] if d['reward'] is None else round(d['reward'],4)} {d['ended_by']:8} reg={d['regraded']} val={m.get('value')} base={m.get('baseline')} ceil={m.get('ceiling')} hib={m.get('higher_is_better')} sub={len(d.get('submissions') or [])} last_sub_t={(d.get('submissions') or [{}])[-1].get('t')} agent={d['agent_sec']:.0f}")
