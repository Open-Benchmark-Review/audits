"""Navigate one OpenWorldEngineer trace.
usage: python3 -I outline.py <trace.json.gz>                 one line per step (tool + short args/output)
       python3 -I outline.py <trace.json.gz> <n> [<n2>]      print steps n..n2 in full (message, reasoning, calls, outputs)
       python3 -I outline.py <trace.json.gz> grep <regex>    steps whose text/calls/outputs match (case-insensitive)
"""
import gzip, json, re, sys
d = json.load(gzip.open(sys.argv[1]))
st = d['steps']
def short(c):
    a = c.get('a') or {}
    s = a.get('command') or a.get('query') or a.get('url') or a.get('path') or a.get('commit') or json.dumps(a)
    return f"{c['f']}: {str(s)[:150]!r} -> {str(c.get('o',''))[:90]!r}"
if len(sys.argv) == 2:
    print({k: d.get(k) for k in ('task','model','attempt','reward','metric','ended_by','regraded','ungraded','graded','agent_sec','budget_sec','turns')})
    print('submissions:', json.dumps(d.get('submissions'))[:1500])
    for s in st:
        calls = s.get('c') or []
        head = f"[{s['n']}] t={s['t']/3600:.2f}h {s['k']}"
        if s.get('m'): head += f" | {s['m'][:140]!r}"
        print(head)
        for c in calls: print('     ', short(c))
elif sys.argv[2] == 'grep':
    rx = re.compile(sys.argv[3], re.I)
    for s in st:
        blob = json.dumps(s)
        if rx.search(blob):
            m = rx.search(blob); print(f"[{s['n']}] ...{blob[max(0,m.start()-150):m.end()+150]}...")
else:
    a = int(sys.argv[2]); b = int(sys.argv[3]) if len(sys.argv) > 3 else a
    for s in st:
        if a <= s['n'] <= b:
            print(f"===== [{s['n']}] t={s['t']/3600:.2f}h {s['k']}")
            if s.get('m'): print('MESSAGE:', s['m'][:4000])
            if s.get('r'): print('REASONING:', s['r'][:4000])
            for c in s.get('c') or []:
                print('CALL', c['f'], json.dumps(c.get('a'))[:3000]); print('OUTPUT', str(c.get('o',''))[:4000])
