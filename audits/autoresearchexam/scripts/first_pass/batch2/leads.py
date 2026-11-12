import json,sys,glob,os
skip=set(sys.argv[3].split(',')) if len(sys.argv)>3 else set()
for f in sorted(glob.glob(os.path.join(sys.argv[1],sys.argv[2],'runs','*.json'))):
    d=json.load(open(f))
    for k,v in (d.get('leads') or {}).items():
        if k in skip: continue
        for seq,txt in v:
            print(d['model'],d['run'],k,seq,repr(txt[:230]))
