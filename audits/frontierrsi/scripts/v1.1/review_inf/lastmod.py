"""For each trajectory: find the last step that modifies the target file, then print later steps' tool outputs matching a regex."""
import json, re, sys
target = sys.argv[1]; rx = re.compile(sys.argv[2], re.I); files = sys.argv[3:]
EDIT_FN = re.compile(r'edit|write|patch|replace|create', re.I)
MOD_CMD = re.compile(r'(>\s*\S*' + re.escape(target) + r'|cp\s+\S+\s+\S*' + re.escape(target) + r'|sed\s+-i[^|;]*' + re.escape(target) + r'|mv\s+\S+\s+\S*' + re.escape(target) + r"|open\(['\"][^'\"]*" + re.escape(target) + r"['\"],\s*['\"]w|write_text|apply_patch)", re.I)
def s(x): return x if isinstance(x, str) else json.dumps(x)
for f in files:
    d = json.load(open(f)); st = (d.get('trajectory') or {}).get('steps') or []
    last = None
    for x in st:
        for c in x.get('tool_calls') or []:
            fn = c.get('function_name') or ''; a = s(c.get('arguments') or {})
            if target in a and (EDIT_FN.search(fn) or MOD_CMD.search(a)):
                last = x['step_id']
    print('####', d.get('trial_id'), 'steps', len(st), 'last-mod', last)
    if last is None: continue
    for x in st:
        if x['step_id'] <= last: continue
        outs = [s(r.get('content', '')) for r in ((x.get('observation') or {}).get('results') or [])]
        msg = s(x.get('message') or '')
        for o in outs + [msg]:
            for m in rx.finditer(o):
                print(f"  [{x['step_id']}] {x.get('source')}: ...{o[max(0,m.start()-200):m.end()+200]!r}")
                break
