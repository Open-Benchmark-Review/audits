import json,ast,sys
base=sys.argv[1]
held=[json.loads(l) for l in open(base+'/tests/held.jsonl')]
samp=[json.loads(l) for l in open(base+'/environment/app/data/samples.jsonl')]
def fd(it):
    for n,c in it['params']['files'].items():
        if n in('api.py','run_tests.py'): continue
        try: t=ast.parse(c)
        except Exception: continue
        for node in t.body:
            if isinstance(node,ast.FunctionDef): yield node.name, ast.get_docstring(node)
S={}
for s in samp:
    for k,d in fd(s): S.setdefault(k,set()).add(d)
tot=name=doc=0
for h in held:
    for k,d in fd(h):
        tot+=1; name+= k in S; doc+= d in S.get(k,())
print('held function instances',tot,'name seen in samples',name,round(name/tot,3),'identical docstring seen',doc,round(doc/tot,3))
# gold: is the correct project in held? compare gold function bodies to any sample body
G={}
for s in samp:
    for n,c in s['params']['files'].items(): pass
print('gold key type', type(held[0]['params'].get('gold')).__name__, str(held[0]['params'].get('gold'))[:200])
