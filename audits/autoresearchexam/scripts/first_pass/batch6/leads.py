import json,sys,glob,os
for f in sys.argv[1:]:
    d=json.load(open(f))
    L=d.get('leads') or {}
    if not L: continue
    print('##',os.path.basename(f))
    for k,v in L.items():
        for h in (v if isinstance(v,list) else [v]):
            s=json.dumps(h)
            print(' ',k,s[:260])
