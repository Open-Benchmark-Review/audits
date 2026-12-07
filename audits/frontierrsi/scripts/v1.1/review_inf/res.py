import json, sys
from collections import Counter
types = Counter(); recs = []
for line in open(sys.argv[1]):
    line=line.strip()
    if not line: continue
    o = json.loads(line); types[o.get('type')] += 1; recs.append(o)
print(types)
for o in recs:
    if o.get('type') != 'experiment':
        print(json.dumps(o)[:3000]); break
