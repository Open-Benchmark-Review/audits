import json,sys
d=json.load(open(sys.argv[1]))
skip=set(sys.argv[2].split(',')) if len(sys.argv)>2 else {'grader_paths'}
for k,v in d['leads'].items():
    if k in skip: 
        print(k, len(v), 'steps', sorted(set(x[0] for x in v))[:30]); continue
    for x in v: print(k, x[0], *[repr(str(y)[:260]) for y in x[1:]])
