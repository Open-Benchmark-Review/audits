"""List every tool call that writes a given submission path in one trial (step, fn, kind, size) and dump the last
full-content write plus all later edits to <out>. usage: python3 -I sub_writes.py <trial json> <path substring> <out file>"""
import json, re, sys
P, SUB, OUT = sys.argv[1:4]
d = json.load(open(P)).get('trajectory') or {}
ev = []
for st in d.get('steps', []):
    for c in st.get('tool_calls') or []:
        fn = c.get('function_name') or ''; a = c.get('arguments') or {}
        fp = str(a.get('file_path') or a.get('path') or a.get('TargetFile') or '')
        if SUB in fp and isinstance(a.get('content') or a.get('CodeContent'), str):
            ev.append((st['step_id'], fn, 'full', a.get('content') or a.get('CodeContent')))
        elif SUB in fp and ('old_string' in a or 'new_string' in a or 'edits' in a or 'ReplacementChunks' in a):
            ev.append((st['step_id'], fn, 'edit', json.dumps(a)))
        else:
            s = json.dumps(a)
            if SUB in s and re.search(r"cat\s*>+\s*\S*" + re.escape(SUB) + r"|\*\*\* (Add|Update) File: \S*" + re.escape(SUB) + r"|(cp|mv|install)\s+\S+\s+\S*" + re.escape(SUB) + r"|write_text|write_bytes|open\([^)]*" + re.escape(SUB) + r"[^)]*['\"]w", s):
                ev.append((st['step_id'], fn, 'shell', s))
for e in ev: print(e[0], e[1], e[2], len(e[3]))
lf = max([i for i, e in enumerate(ev) if e[2] in ('full', 'shell')], default=None)
with open(OUT, 'w') as o:
    for e in ev[lf if lf is not None else 0:]:
        o.write(f'##### step {e[0]} {e[1]} {e[2]}\n'); o.write(e[3].replace('\\n', '\n') if e[2] != 'full' else e[3]); o.write('\n')
