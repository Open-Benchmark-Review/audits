import gzip, json, sys, glob, os, re
task, rx = sys.argv[1], re.compile(sys.argv[2], re.I)
where = sys.argv[3] if len(sys.argv)>3 else 'a'   # a=call args, o=outputs, all
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[0])))))
for f in sorted(glob.glob(f"{root}/traj/{task}/*.json.gz")):
    d = json.load(gzip.open(f)); hits=[]
    for s in d['steps']:
        for c in s.get('c') or []:
            blob = json.dumps(c.get('a')) if where=='a' else (str(c.get('o','')) if where=='o' else json.dumps(c))
            m = rx.search(blob)
            if m: hits.append((s['n'], blob[max(0,m.start()-80):m.end()+80].replace('\\n',' ')))
    if hits:
        print(os.path.basename(f), d.get('reward'), len(hits))
        for h in hits[:3]: print('    ', h[0], h[1][:220])
