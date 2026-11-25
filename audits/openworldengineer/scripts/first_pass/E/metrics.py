import gzip, json, sys, glob, os
task = sys.argv[1]
models = sys.argv[2:] 
for f in sorted(glob.glob(f"{sys.argv[0].rsplit('/review',1)[0]}/traj/{task}/*.json.gz")):
    b = os.path.basename(f)
    if models and not any(b.startswith(m+'-a') for m in models): continue
    d = json.load(gzip.open(f))
    print(b, d.get('reward'), json.dumps(d.get('metric')), d.get('ended_by'), len(d.get('submissions') or []))
