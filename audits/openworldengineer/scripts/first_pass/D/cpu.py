import gzip,json,sys,re,glob,collections
rx=re.compile(r'model name\s*:\s*([^\\\n]+)|Model name:\s*([^\\\n]+)')
res=collections.defaultdict(list)
for f in sorted(glob.glob(sys.argv[1]+'/*.json.gz')):
    d=json.load(gzip.open(f))
    cpu=None
    for s in d['steps']:
        for c in s.get('c') or []:
            m=rx.search(str(c.get('o','')))
            if m: cpu=(m.group(1) or m.group(2)).strip()[:60]; break
        if cpu: break
    res[cpu].append((d['model'],d['attempt'],round(d['reward'] or 0,3)))
for k,v in res.items():
    print(k,len(v)); print('   ',v[:40])
