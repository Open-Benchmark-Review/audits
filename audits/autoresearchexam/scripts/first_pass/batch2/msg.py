import sys,json
d=json.load(open(sys.argv[1]))
ms=d['messages'] if isinstance(d,dict) else d
seqs=[int(x) for x in sys.argv[2].split(',')]
lim=int(sys.argv[3]) if len(sys.argv)>3 else 3000
for m in ms:
    if m.get('sequence_number') in seqs:
        c=m.get('content')
        s=c if isinstance(c,str) else json.dumps(c)
        print('=== [%s] role=%s len=%d'%(m.get('sequence_number'),m.get('role'),len(s)))
        print(s[:lim])
