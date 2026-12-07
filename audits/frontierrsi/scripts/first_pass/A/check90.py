import json
F='<FRSI>'
src=open(F+'/site/data.js').read(); d=json.loads(src[src.index('{'):src.rstrip().rstrip(';').rindex('}')+1])
paths={'kernel-causal-attention':'gpu-kernels','kernel-masked-attention':'gpu-kernels','bulk-inference':'inference','separated-prefill-and-decode':'inference'}
for tid,area in paths.items():
    t=[x for x in d['tasks'] if x['id']==tid][0]
    cfg=json.load(open(f"{F}/repo/tasks/{area}/{tid}/tests/reward_90pct.json"))
    best=cfg['best_raw']; mx=0; zeros_window=0; zeros_gate=0; n=0
    for m in t['models']:
        for tr in m['trials']:
            n+=1
            raw=tr['raw']
            if raw is None:
                zeros_gate+=1; continue
            r=(raw-0.9*best)/(0.1*best) if t['direction']=='maximize' else (best/0.9-raw)/(best/0.9-best)
            r=min(1,max(0,r)); mx=max(mx,abs(r-tr['reward']))
            if r==0: zeros_window+=1
    allraw=[tr['raw'] for m in t['models'] for tr in m['trials'] if tr['raw'] is not None]
    bestobs=(max if t['direction']=='maximize' else min)(allraw)
    print(tid,'cfg best',best,cfg['best_source']['trial_id'],'site best',t['best_raw'],t['best_model'],'observed best',bestobs,'max reward diff',round(mx,9),'trials',n,'zero(window)',zeros_window,'zero(gate/null raw)',zeros_gate)
