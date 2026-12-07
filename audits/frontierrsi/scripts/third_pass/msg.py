import json,sys
d=json.load(open(sys.argv[1])); a=int(sys.argv[2]); b=int(sys.argv[3]); n=int(sys.argv[4]) if len(sys.argv)>4 else 3000
for x in d['trajectory']['steps']:
    if a<=x['step_id']<=b and (x.get('message') or '').strip():
        print(f"[{x['step_id']}]", x['message'][:n]); print()
