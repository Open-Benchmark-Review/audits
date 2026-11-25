import json,gzip,sys,re,glob,os
rx=re.compile(sys.argv[2]); 
for f in sorted(glob.glob(sys.argv[1])):
    d=json.load(gzip.open(f)); last=None; best=None
    for s in d['steps']:
        for c in s.get('c') or []:
            for m in rx.finditer(str(c.get('o',''))):
                v=float(m.group(1)); last=(s['n'],v); best=max(best or v, v)
    print(os.path.basename(f), 'reward',d['reward'],'hidden',(d.get('metric') or {}).get('value'),'dev_last',last,'dev_best',best)
