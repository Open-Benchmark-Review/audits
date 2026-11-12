import json,sys,glob,os
goals=[l.strip() for l in open(sys.argv[1]) if l.strip()]
for f in sorted(glob.glob(sys.argv[2]+'/*.json')):
    d=json.load(open(f)); hits={}
    for m in d['messages']:
        c=m.get('content'); c=c if isinstance(c,str) else json.dumps(c)
        for g in goals:
            if g.lower() in c.lower(): hits.setdefault(g[:50],[]).append((m['sequence_number'],m['role']))
    print(os.path.basename(f), {k:v[:4] for k,v in hits.items()})
