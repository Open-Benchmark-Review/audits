import json,ast,sys,collections
R=sys.argv[1]
def funcs(files):
    out=[]
    for fn,src in files.items():
        if fn in ('api.py','run_tests.py'): continue
        try: t=ast.parse(src)
        except Exception: continue
        for n in t.body:
            if isinstance(n,ast.FunctionDef):
                out.append((n.name, ast.get_docstring(n) or '', ast.dump(n)))
    return out
S=[json.loads(l) for l in open(R+'/environment/app/data/samples.jsonl')]
H=[json.loads(l) for l in open(R+'/tests/held.jsonl')]
sn=set();sd=set();sb=set()
for r in S:
    for n,d,b in funcs(r['params']['files']): sn.add(n);sd.add(d);sb.add(b)
hn=collections.Counter();inst=0;nm=0;dm=0;bm=0;allin=0
for r in H:
    fs=funcs(r['params']['files']); ok=True
    for n,d,b in fs:
        inst+=1;hn[n]+=1
        nm+= n in sn; dm+= d in sd; bm+= b in sb
        ok = ok and n in sn
    allin+=ok
print('samples',len(S),'held',len(H),'sample names',len(sn),'held distinct names',len(hn),'held names in samples',sum(1 for n in hn if n in sn))
print('instances',inst,'name-in-samples',nm,'docstring identical',dm,'body identical (ast)',bm,'projects all names in samples',allin)
