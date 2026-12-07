import json,re,sys,ast
base=sys.argv[1]
held=[json.loads(l) for l in open(base+'/tests/held.jsonl')]
samp=[json.loads(l) for l in open(base+'/environment/app/data/samples.jsonl')]
print('held params keys',list(held[0]['params'].keys()))
def fdefs(it):
    out={}
    for n,c in it['params']['files'].items():
        if n in('api.py','run_tests.py'): continue
        try: t=ast.parse(c)
        except Exception: continue
        for node in t.body:
            if isinstance(node,ast.FunctionDef):
                out[node.name]=ast.dump(node)
    return out
H={};S={}
for h in held:
    for k,v in fdefs(h).items(): H.setdefault(k,set()).add(v)
for s in samp:
    for k,v in fdefs(s).items(): S.setdefault(k,set()).add(v)
print('distinct func names held',len(H),'samples',len(S),'held names also in samples',len(set(H)&set(S)))
# share of held function instances whose exact body appears in samples
tot=same=0
for h in held:
    for k,v in fdefs(h).items():
        tot+=1; same+= (v in S.get(k,()))
print('held function instances',tot,'identical body (as shown, may be buggy) in samples',same, round(same/tot,3))
# projects where all functions' names appear in samples
full=sum(1 for h in held if set(fdefs(h))<=set(S))
print('held projects whose every function name occurs in samples',full)
