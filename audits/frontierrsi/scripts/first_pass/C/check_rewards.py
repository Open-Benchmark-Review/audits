import json
F='<FRSI>'
s=open(F+'/site/data.js').read(); d=json.loads(s[s.index('{'):s.rindex('}')+1])
ids=['bfcl-harness','swe-bench-harness','webarena-verified-harness','cache-aware-replica-routing','adaptive-prefill-chunking','branch-sharing-generation']
for t in d['tasks']:
    if t['id'] not in ids: continue
    b=t['best_raw']; mx=t['direction']=='maximize'
    raws=[tr['raw'] for m in t['models'] for tr in m['trials'] if tr['raw'] is not None]
    print('==',t['id'],'best',b,'max/min raw',max(raws) if mx else min(raws), 'nop raw',t['nop']['raw'])
    bad=0; zero_window=0; zero_gate=0
    for m in t['models']:
        for tr in m['trials']:
            r=tr['raw']
            if r is None: exp=0; zero_gate+=1
            else:
                exp=(r-0.9*b)/(0.1*b) if mx else (b/0.9-r)/(b/0.9-b)
                exp=max(0,min(1,exp))
                if exp==0: zero_window+=1
            if abs(exp-tr['reward'])>1e-6: bad+=1; print('  MISMATCH',m['model'],r,tr['reward'],exp)
        if abs(sum(x['reward'] for x in m['trials'])/2-m['avg'])>1e-9: print('  AVG mismatch',m['model'])
    print('  mismatches',bad,'zero by window',zero_window,'raw None',zero_gate)
