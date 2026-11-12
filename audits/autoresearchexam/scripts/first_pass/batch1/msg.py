import json,sys
d=json.load(open(sys.argv[1]))
want=[int(x) for x in sys.argv[2].split(',')]
lim=int(sys.argv[3]) if len(sys.argv)>3 else 3000
grep=sys.argv[4] if len(sys.argv)>4 else None
for m in d['messages']:
    if m.get('sequence_number') in want:
        c=m.get('content')
        if not isinstance(c,str): c=json.dumps(c)
        if grep:
            i=c.find(grep); 
            if i<0: print('---',m['sequence_number'],'(no match)'); continue
            c=c[max(0,i-lim//2):i+lim//2]
        print('---',m['sequence_number'],m.get('role'), '\n', c[:lim])
