import json,sys
s=open(sys.argv[1]).read(); i=s.index('window.RWE_DATA = ')+len('window.RWE_DATA = ')
D,_=json.JSONDecoder().raw_decode(s[i:])
print(list(D.keys()))
diff={}
for m,tasks in D['results'].items():
    for t,v in tasks.items():
        if any(abs(a-b)>1e-4 for a,b in zip(v['scores'],v['raw'])): diff.setdefault(t,set()).add(m)
for t,ms in diff.items(): print(t,len(ms))
tasks = D.get('tasks')
if isinstance(tasks,list):
    for t in tasks:
        if t.get('anchors',{}).get('baseline'): print(t.get('slug') or t.get('id'), t['anchors'])
