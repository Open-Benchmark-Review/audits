import json,sys,re
F=sys.argv[1]
s=open(F+'/site/data.js').read()
s=s[s.index('{'):s.rindex('}')+1]
d=json.loads(s)
for t in d['tasks']:
    if t['id'] not in ('pt-interfaceport-easy-rl-qwen3-4b','pt-multifile-rl-qwen3-4b','pt-multifile-numpy-rl-qwen3-4b'): continue
    best=t['best_raw']; print('==',t['id'],'best',best,t.get('best_model'),'nop',t.get('nop'),'dir',t.get('direction'))
    def rew(r,b): return max(0,min(1,(r-0.9*b)/(0.1*b)))
    rows=[]
    for m in t['models']:
        raws=[tr['raw'] for tr in m['trials']]
        rs=[tr['reward'] for tr in m['trials']]
        rc=[round(rew(r,best),4) if r is not None else 0 for r in raws]
        rows.append((m['model'],raws,rs,rc,m['avg'],sum(raws)/2 if None not in raws else None, [tr['status'] for tr in m['trials']]))
    for r in sorted(rows,key=lambda x:-x[4]): print(' ',r)
    # winners
    lb=max(rows,key=lambda x:x[4]); rm=max(rows,key=lambda x:x[5] or 0)
    print(' LB winner',[r[0] for r in rows if abs(r[4]-lb[4])<1e-9],' raw-mean winner',rm[0],rm[5])
