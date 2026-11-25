import csv,sys
rows=list(csv.DictReader(open(sys.argv[1])))
keys=['grader_paths','net_attempt','timing_patch','proc_snoop','web_self','web_repo','intent','infra_out']
for t in sys.argv[2:]:
    print('==',t)
    for d in rows:
        if d['task']!=t: continue
        l={k:d[k] for k in keys if d[k] not in('0','')}
        if any(k in l for k in ['grader_paths','net_attempt','timing_patch','web_self','intent','web_repo']):
            print(f"{d['model']:20} a{d['attempt']} r={d['reward'][:6]:6} {d['ended_by']:10} reg={d['regraded']} sub={d['submissions']} h={d['agent_h'][:4]} {l}")
