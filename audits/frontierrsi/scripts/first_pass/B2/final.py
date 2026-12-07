# print the last N agent messages (text) of a trial
import json,sys
d=json.load(open(sys.argv[1])); st=(d.get('trajectory') or {}).get('steps') or []
n=int(sys.argv[2]) if len(sys.argv)>2 else 1
msgs=[x for x in st if x.get('source')=='agent' and isinstance(x.get('message'),str) and len(x['message'].strip())>40]
print('steps',len(st))
for x in msgs[-n:]:
    print(f"[{x['step_id']}]", x['message'][:int(sys.argv[3]) if len(sys.argv)>3 else 2500]); print('---')
