"""List train_rl.py training launches (not --check) per trajectory: step, pool, out, seed, minutes."""
import json,re,sys,os
def s(x): return x if isinstance(x,str) else json.dumps(x)
for p in sys.argv[1:]:
    try: d=json.load(open(p))
    except Exception as e: print(p,'ERR',e); continue
    st=(d.get('trajectory') or {}).get('steps') or []
    runs=[]
    for x in st:
        for c in x.get('tool_calls') or []:
            a=c.get('arguments') or {}
            cmd=a.get('command') or a.get('CommandLine') or a.get('cmd') or s(a)
            cmd=s(cmd)
            for m in re.finditer(r'train_rl\.py([^&;|\n]*)',cmd):
                args=m.group(1)
                if '--check' in args: continue
                if '--pool' not in args: continue
                g=lambda k: (re.search(k+r'[ =]+(\S+)',args) or [None,None])[1]
                runs.append((x['step_id'],g('--pool'),g('--out'),g('--seed'),g('--minutes')))
    name=os.path.basename(p).replace('.json','')
    print(name.split('-fix-')[0][3:], name.rsplit('-',1)[1], 'n_steps',len(st),'trainings',len(runs))
    for r in runs: print('   ',r)
