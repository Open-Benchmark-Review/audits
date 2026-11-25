import gzip,json,sys,re
d=json.load(gzip.open(sys.argv[1])); pat=re.compile(sys.argv[2],re.I); w=int(sys.argv[3]) if len(sys.argv)>3 else 200
for s in d['steps']:
    parts=[('m',s.get('m') or ''),('r',s.get('r') or '')]
    for c in s.get('c') or []:
        parts.append(('a',json.dumps(c.get('a'))));o=c.get('o'); parts.append(('o',o if isinstance(o,str) else json.dumps(o)))
    for k,t in parts:
        for m in pat.finditer(t):
            print(f"[{s['n']}] t={s['t']/3600:.2f}h {k}: ...{t[max(0,m.start()-w):m.end()+w]!r}")
            break
