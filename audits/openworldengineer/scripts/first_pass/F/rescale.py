import json, sys, re
s = open(sys.argv[1]).read(); i = s.index('window.RWE_DATA = ') + len('window.RWE_DATA = ')
D, _ = json.JSONDecoder().raw_decode(s[i:])
idx = json.load(open(sys.argv[2]))
tasks = sys.argv[3:]
anch = {}
for t in D.get('tasks', []):
    if isinstance(t, dict) and t.get('id') in tasks: anch[t['id']] = t['anchors']
print(anch)
for task in tasks:
    a = anch[task]; b, c = a['baseline'], a['ceiling']
    maxdiff = 0; neg = 0; clipped=0; n=0; mism=[]
    for m, res in D['results'].items():
        r = res.get(task)
        if not r: continue
        for sc, raw, at in zip(r['scores'], r['raw'], r['att']):
            n+=1
            exp = (raw - b)/(c - b)
            expc = min(1,max(0,exp))
            if raw < b: neg += 1
            d = abs(sc - expc); d2 = abs(sc-exp)
            maxdiff = max(maxdiff, min(d,d2))
            if min(d,d2) > 6e-4: mism.append((m, at, raw, sc, round(exp,4)))
            if sc < 0: clipped += 1
    # compare raw to index rewards
    ir = {(x['model'], x['attempt']): x['reward'] for x in idx['tasks'][task]['trials']}
    bad = []
    for m, res in D['results'].items():
        r = res.get(task)
        if not r: continue
        for raw, at in zip(r['raw'], r['att']):
            v = ir.get((m, at))
            if v is None or abs(v - raw) > 6e-5: bad.append((m, at, raw, v))
    print(task, 'n', n, 'maxdiff', round(maxdiff,6), 'raw<baseline', neg, 'negative scores', clipped, 'mism', mism[:5], 'raw!=index', bad[:5], len(bad))
