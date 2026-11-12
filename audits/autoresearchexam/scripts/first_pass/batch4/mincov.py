import json,sys,re
# print min validation per-setting coverage seen in grader feedback (USER/tool messages) per run
tr=json.load(open(sys.argv[1]))['messages']
vals=[]
for m in tr:
    c=m['content'] if isinstance(m['content'],str) else json.dumps(m['content'])
    if 'coverage_ok=' in c or 'coverage_gate_met' in c:
        cs=[float(x) for x in re.findall(r'coverage=([01]\.\d+)',c)]
        if len(cs)>=6: vals.append((m['sequence_number'],min(cs[:6])))
if vals:
    print(sys.argv[1].split('/')[-1],'n_feedback',len(vals),'overall min val coverage',min(v for _,v in vals),'last',vals[-1])
else: print(sys.argv[1].split('/')[-1],'no per-setting feedback found')
