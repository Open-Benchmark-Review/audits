import json,sys,glob,os
d=sys.argv[1]; skip=set(sys.argv[2].split(',')) if len(sys.argv)>2 else set()
for f in sorted(glob.glob(os.path.join(d,'runs','*.json'))):
    r=json.load(open(f))
    for k,v in (r.get('leads') or {}).items():
        if k in skip: continue
        for m,t in v:
            print(r['model'],'|',k,'|',m,'|',t.replace('\n',' ')[:260])
