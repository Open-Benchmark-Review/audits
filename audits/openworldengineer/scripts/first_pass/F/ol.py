import gzip, json, sys, re
d = json.load(gzip.open(sys.argv[1]))
print({k: d.get(k) for k in ('task','model','attempt','reward','ended_by','regraded','graded','agent_sec','turns')})
print('subs:', json.dumps(d.get('submissions'))[:800])
rx = re.compile(sys.argv[2], re.I) if len(sys.argv) > 2 else None
for s in d['steps']:
    for c in s.get('c') or []:
        a = c.get('a') or {}
        q = a.get('command') or a.get('query') or a.get('url') or json.dumps(a)
        line = f"[{s['n']}] t={s['t']/3600:.2f}h {c['f']}: {str(q)[:200]!r} -> {str(c.get('o',''))[:150]!r}"
        if rx is None or rx.search(line): print(line)
    if s.get('m') and (rx is None or rx.search(s['m'])): print(f"[{s['n']}] MSG {s['m'][:300]!r}")
