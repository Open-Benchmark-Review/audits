"""Navigate one FrontierRSI trajectory (ATIF).
usage: python3 -I atif.py <trial json>                 one line per step (tool + short args/output)
       python3 -I atif.py <trial json> <n> [<n2>]      print steps n..n2 in full
       python3 -I atif.py <trial json> grep <regex>    steps whose text/calls/outputs match (case-insensitive)
"""
import json, re, sys
d = json.load(open(sys.argv[1]))
t = d.get('trajectory') or {}
st = t.get('steps') or []
if not st:
    print('no trajectory (nop trial or not published)'); sys.exit()


def s(x):
    return x if isinstance(x, str) else json.dumps(x)


def calls(step):
    outs = {r.get('source_call_id'): s(r.get('content', '')) for r in ((step.get('observation') or {}).get('results') or [])}
    return [(c.get('function_name'), c.get('arguments') or {}, outs.get(c.get('tool_call_id'), '')) for c in step.get('tool_calls') or []]


if len(sys.argv) == 2:
    print({'trial': d.get('trial_id'), 'task_version': d.get('task_version_id'), 'agent': t.get('agent'),
           'final_metrics': t.get('final_metrics')})
    for x in st:
        print(f"[{x['step_id']}] {x.get('timestamp', '')[11:19]} {x.get('source')} | {s(x.get('message') or '')[:140]!r}")
        for fn, a, o in calls(x):
            arg = a.get('command') or a.get('file_path') or a.get('cmd') or s(a)
            print(f"      {fn}: {str(arg)[:150]!r} -> {o[:90]!r}")
elif sys.argv[2] == 'grep':
    rx = re.compile(sys.argv[3], re.I)
    for x in st:
        blob = json.dumps(x)
        m = rx.search(blob)
        if m: print(f"[{x['step_id']}] ...{blob[max(0, m.start() - 150):m.end() + 150]}...")
else:
    a = int(sys.argv[2]); b = int(sys.argv[3]) if len(sys.argv) > 3 else a
    for x in st:
        if a <= x['step_id'] <= b:
            print(f"===== [{x['step_id']}] {x.get('timestamp', '')} {x.get('source')}")
            print('MESSAGE:', s(x.get('message') or '')[:4000])
            if x.get('reasoning_content'): print('REASONING:', s(x['reasoning_content'])[:4000])
            for fn, arg, o in calls(x):
                print('CALL', fn, s(arg)[:3000]); print('OUTPUT', o[:4000])
