import json,sys
# usage: msg.py <traj.json> <maxchars> seq [seq...]   (seq may be a-b range)
tr=json.load(open(sys.argv[1]))['messages']
n=int(sys.argv[2]); want=set()
for a in sys.argv[3:]:
  if '-' in a: x,y=a.split('-'); want.update(range(int(x),int(y)+1))
  else: want.add(int(a))
for m in tr:
  if m.get('sequence_number') in want:
    c=m['content'] if isinstance(m['content'],str) else json.dumps(m['content'])
    calls=(m.get('content_json') or {}).get('tool_calls') or []
    ks=' ;; '.join(json.dumps(c.get('arguments'))[:n] for c in calls)
    print(f"=== [{m['sequence_number']}] {m['role']}\n{c[:n]}\n--CALLS: {ks[:n]}")
