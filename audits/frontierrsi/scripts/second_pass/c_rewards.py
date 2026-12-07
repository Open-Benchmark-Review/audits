import json
F='<FRSI>'
s=open(F+'/site/data.js').read(); d=json.loads(s[s.index('{'):s.rindex('}')+1])
def rew(raw,best,mx):
    if raw is None: return 0.0
    r=(raw-0.9*best)/(0.1*best) if mx else (best/0.9-raw)/(best/0.9-best)
    return max(0.0,min(1.0,r))
for t in d['tasks']:
    if t['id'] not in ('bfcl-harness','swe-bench-harness','webarena-verified-harness','branch-sharing-generation'): continue
    mx=t['direction']=='maximize'; best=t['best_raw']
    print('==',t['id'],'best',round(best,4),'threshold',round(0.9*best if mx else best/0.9,4))
    mism=0; avgs={}
    for m in t['models']:
        rs=[rew(x['raw'],best,mx) for x in m['trials']]
        mism+=sum(abs(a-x['reward'])>1e-9 for a,x in zip(rs,m['trials']))
        avgs[m['model'] if 'model' in m else m['name']]=sum(rs)/2
    print(' mismatches',mism, sorted(avgs.items(),key=lambda x:-x[1])[:4])
    if mx and 'harness' in t['id']:
        n=24 if t['id']!='swe-bench-harness' else 12
        for k in range(n,0,-1):
            print('  ',f'{k}/{n}',round(rew(k/n,best,mx),3),end='')
            if rew(k/n,best,mx)==0: break
        print()
    # best by grader raw (avg raw) vs reward
    if not mx:
        print(' mean raw per model', sorted([( (m.get('model') or m.get('name')), sum(x['raw'] for x in m['trials'] if x['raw'])/max(1,sum(1 for x in m['trials'] if x['raw']))) for m in t['models']], key=lambda x:x[1])[:3])
