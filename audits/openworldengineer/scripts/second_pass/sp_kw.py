import json,gzip,re,sys,glob,collections
OWE='<OWE>'
pat=sys.argv[2]
for f in sorted(glob.glob(OWE+'/traj/stateful-parquet/%s-a*.json.gz'%sys.argv[1])):
    d=json.load(gzip.open(f)); c=collections.Counter()
    for s in d['steps']:
        b=json.dumps(s)
        for m in re.finditer(pat,b): c[m.group(0)]+=1
    print(f.split('/')[-1][:-8], d['reward'], len(d['submissions']), dict(c))
