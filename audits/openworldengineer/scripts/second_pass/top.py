import json,gzip,sys
t=json.load(gzip.open(sys.argv[1]))
for k,v in t.items():
    if k=='steps': print('steps',len(v)); continue
    s=json.dumps(v); print(k, s[:1500])
