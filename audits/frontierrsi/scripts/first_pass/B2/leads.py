import json,glob,sys
L='<FRSI>/screen/leads/'
types=sys.argv[1].split(',')
for f in sorted(glob.glob(L+'pt-*.json')):
    if not any(t in f for t in ('interfaceport','multifile','chained')): continue
    d=json.load(open(f))
    for t in types:
        for x in d['leads'].get(t,[]):
            print(d['trial'].split('qwen3-4b-')[1], d['model'].split('/')[-1], t, x[0], x[1], '|', str(x[2] if len(x)>2 else '')[:160].replace('\n',' '), '|', str(x[3])[:120].replace('\n',' ') if len(x)>3 else '')
