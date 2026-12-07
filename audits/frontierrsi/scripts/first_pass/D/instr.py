import json,sys,hashlib
for p in sys.argv[1:]:
    d=json.load(open(p)); st=d['trajectory']['steps']
    m=st[0]['message']; m=m if isinstance(m,str) else json.dumps(m)
    print('#####',p.split('/')[-1],'sha',hashlib.sha256(m.encode()).hexdigest()[:10],len(m))
    if '--full' in sys.argv[0:1]: pass
    print(m)
