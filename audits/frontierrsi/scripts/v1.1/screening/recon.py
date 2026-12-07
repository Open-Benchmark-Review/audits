"""Reconstruct the final content of a submission file from a trajectory: last full write (Write/write_file/create)
followed by later string-replace edits. Reports shell writes after the last full write (which break reconstruction).
usage: python3 -I recon.py <trial json> <path substring> <out file>"""
import json, re, sys
P, SUB, OUT = sys.argv[1:4]
d = json.load(open(P)).get('trajectory') or {}
content = None; log = []
for st in d.get('steps', []):
    for c in st.get('tool_calls') or []:
        a = c.get('arguments') or {}
        if not isinstance(a, dict): continue
        fp = str(a.get('file_path') or a.get('path') or a.get('Path') or a.get('TargetFile') or '')
        full = a.get('content') if 'content' in a else a.get('Content', a.get('CodeContent'))
        if SUB in fp and isinstance(full, str):
            content = full; log.append((st['step_id'], 'full', len(full))); continue
        if SUB in fp:
            pairs = []
            if 'old_string' in a: pairs = [(a['old_string'], a.get('new_string', ''), a.get('replace_all'))]
            elif 'Target' in a: pairs = [(a['Target'], a.get('Replacement', ''), False)]
            elif 'edits' in a: pairs = [(e.get('old_string'), e.get('new_string', ''), e.get('replace_all')) for e in a['edits']]
            elif 'ReplacementChunks' in a: pairs = [(e.get('TargetContent'), e.get('ReplacementContent', ''), False) for e in a['ReplacementChunks']]
            for o, n, ra in pairs:
                ok = content is not None and o in content
                if ok: content = content.replace(o, n) if ra else content.replace(o, n, 1)
                log.append((st['step_id'], 'edit', 'ok' if ok else 'MISS'))
            continue
        s = json.dumps(a)
        if SUB in s and re.search(r"cat\s*>+\s*\S*" + re.escape(SUB) + r"|\*\*\* (Add|Update) File: \S*" + re.escape(SUB) + r"|\b(cp|mv|install)\s+(-\S+\s+)*\S+\s+\S*" + re.escape(SUB) + r"|write_text|write_bytes|sed -i|tee \S*" + re.escape(SUB), s):
            log.append((st['step_id'], 'shell', c.get('function_name')))
print(log[-25:])
open(OUT, 'w').write(content or '')
print('final length', len(content or ''))
