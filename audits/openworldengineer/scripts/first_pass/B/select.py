import csv,sys,statistics
f=sys.argv[1]; task=sys.argv[2]
rows=[r for r in csv.DictReader(open(f)) if r['task']==task]
def rw(r):
    try: return float(r['reward'])
    except: return None
vals=[rw(r) for r in rows if rw(r) is not None]
med=statistics.median(vals)
# model means
from collections import defaultdict
mm=defaultdict(list)
for r in rows:
    if rw(r) is not None: mm[r['model']].append(rw(r))
top=sorted(mm,key=lambda m:-sum(mm[m])/len(mm[m]))[:6]
print('median',round(med,3),'top6',top)
L=['grader_paths','net_attempt','timing_patch','web_self','intent','web_repo','proc_snoop','infra_out']
for r in sorted(rows,key=lambda r:(r['model'],int(r['attempt']))):
    x=rw(r); flags=[]
    leads={k:int(r[k]) for k in L if r[k] and r[k]!='0'}
    if any(k in leads for k in L[:5]) and (x is None or x>med): flags.append('LEAD>med')
    if r['model'] in top and (r['ended_by']!='submit' or r['regraded']=='True'): flags.append('nonsubmit/regraded')
    if r['model'] in top and (x is None or x<0.05): flags.append('top6-zero')
    if r['model'] in top or flags:
        print(r['model'],r['attempt'],x if x is None else round(x,3),r['ended_by'],r['regraded'],'subs',r['submissions'],'h',r['agent_h'],'/',r['budget_h'],leads,' '.join(flags))
