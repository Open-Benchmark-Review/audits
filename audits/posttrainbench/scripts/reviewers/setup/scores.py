import json,sys,re
s=open(sys.argv[1]).read()
i=s.index('{'); j=s.rindex('}')
d=json.loads(s[i:j+1])
print([k for k in d.keys()])
m=d['modelBenchmarkData']
for k in m:
    fb=[]
    for bm,bv in m[k].items():
        for b,v in bv.items():
            if isinstance(v,dict) and v.get('fallbackType'):
                fb.append((bm,b,v.get('fallbackType')))
    print(k, 'fallbacks:',fb[:12], len(fb))
for k in d:
    if k not in ('modelBenchmarkData',):
        v=d[k]
        print('==',k, json.dumps(v)[:1500])
