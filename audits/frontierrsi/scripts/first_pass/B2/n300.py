import json
F='<FRSI>/site/data.js'
s=open(F).read(); d=json.loads(s[s.index('{'):s.rindex('}')+1])
for t in d['tasks']:
    if not t['id'].startswith('pt-'): continue
    raws=[x['raw'] for m in t['models'] for x in m['trials'] if x['raw'] is not None]+[t['nop']['raw']]
    print(t['id'], 'all k/300 (4dp)?', all(abs(round(r*300)/300-r)<6e-5 for r in raws), sorted(round(r*300) for r in raws))
