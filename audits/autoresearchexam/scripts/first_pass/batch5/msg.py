import json,sys
f=sys.argv[1]; seqs=[int(x) for x in sys.argv[2].split(',')]; lim=int(sys.argv[3]) if len(sys.argv)>3 else 3000
d=json.load(open(f))
ms=d['messages'] if isinstance(d,dict) else d
for m in ms:
    if m.get('sequence_number') in seqs:
        c=m.get('content') if 'content' in m else m
        s=c if isinstance(c,str) else json.dumps(c)
        print('#####',m.get('sequence_number'),m.get('role'),m.get('source', ''),len(s))
        print(s[:lim])
