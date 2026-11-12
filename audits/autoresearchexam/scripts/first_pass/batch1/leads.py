import json,sys,glob,os
t=sys.argv[2]; skip=set(sys.argv[3].split(',')) if len(sys.argv)>3 else set()
for f in sorted(glob.glob(os.path.join(sys.argv[1],t,'runs','*.json'))):
    d=json.load(open(f))
    L=d.get('leads') or {}
    for k,v in L.items():
        if k in skip: continue
        for n,s in v:
            print(f"{d['model']:16s} {k:20s} [{n}] {s[:230]}")
