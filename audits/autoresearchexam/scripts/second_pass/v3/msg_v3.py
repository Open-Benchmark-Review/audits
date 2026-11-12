import json,sys
p=sys.argv[1]; seqs=[int(x) for x in sys.argv[2].split(',')]
lim=int(sys.argv[3]) if len(sys.argv)>3 else 4000
d=json.load(open(p))
for m in d['messages']:
    if m.get('sequence_number') in seqs:
        c=m.get('content')
        if not isinstance(c,str): c=json.dumps(c)
        print('=====',m.get('sequence_number'),m.get('role'))
        print(c[:lim])
