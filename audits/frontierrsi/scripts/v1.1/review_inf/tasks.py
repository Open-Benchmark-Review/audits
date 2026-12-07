import json, sys
p = sys.argv[1]
txt = open(p).read()
d = json.loads(txt[txt.index('{'):].rstrip().rstrip(';'))
want = sys.argv[2:]
for t in d['tasks']:
    if t['id'] not in want: continue
    print('=====', t['id'], {k: t.get(k) for k in ('metric','direction','best_raw','best_model','anchor_raw','anchor_from','nop','version','task_version')})
    print('keys', [k for k in t.keys()])
    a = t['anchor_raw']; mx = t['direction'] == 'maximize'
    for m in t['models']:
        rs = []
        for tr in m['trials']:
            raw = tr.get('raw'); r = tr.get('reward')
            if raw is None: exp = 0.0
            elif mx: exp = min(1, max(0, (raw - 0.9*a)/(0.1*a)))
            else: exp = min(1, max(0, (a/0.9 - raw)/(a/0.9 - a)))
            flag = '' if abs(exp - (r or 0)) < 1e-6 or tr.get('status') not in (None,'success') else ' MISMATCH exp=%.4f' % exp
            rs.append('%s raw=%s r=%.3f %s%s' % (str(tr.get('id') or tr.get('trial') or '')[-6:], None if raw is None else round(raw,4), r or 0, tr.get('status'), flag))
        print(' ', m.get('name') or m.get('model'), 'avg=%.3f' % (sum((tr.get('reward') or 0) for tr in m['trials'])/max(1,len(m['trials']))))
        for x in rs: print('     ', x)
    print('trial keys', list(t['models'][0]['trials'][0].keys()), 'model keys', list(t['models'][0].keys()))
