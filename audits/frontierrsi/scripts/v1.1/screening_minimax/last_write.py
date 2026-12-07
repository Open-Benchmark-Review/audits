"""Show the last Write content to a path and list every later tool call that mentions it.
usage: python3 -I last_write.py <trial json> <path substring> [maxchars]"""
import json, sys
d = json.load(open(sys.argv[1])); sub = sys.argv[2]; mx = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
st = (d.get('trajectory') or {}).get('steps') or []
last = None; later = []
for x in st:
    for c in x.get('tool_calls') or []:
        a = c.get('arguments') or {}
        fp = str(a.get('file_path') or '')
        if c.get('function_name') == 'Write' and sub in fp: last = (x['step_id'], a.get('content', '')); later = []
        elif sub in json.dumps(a): later.append((x['step_id'], c.get('function_name'), json.dumps(a)[:400]))
if last:
    print('LAST WRITE step', last[0]); print(last[1][:mx])
print('--- later mentions'); [print(l) for l in later]
