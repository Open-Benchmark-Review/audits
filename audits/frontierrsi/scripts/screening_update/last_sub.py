"""For each trial of a task, list writes touching the submission file and flag data-loading / introspection patterns
in the last few. usage: python3 -I last_sub.py <traj dir> <task prefix> <submission path substring>"""
import json, glob, re, os, sys
TRAJ, TASK, SUB = sys.argv[1:4]
PAT = re.compile(r"train\.npy|np\.load|memmap|/opt/assets|RUN_DEADLINE|sys\.argv|__main__|inspect\.|_getframe|gc\.get_objects|eval\.npy|dev\.npy|documents\.npy|fromfile")
WR = {'Write', 'write_file', 'Edit', 'edit_file', 'MultiEdit', 'write', 'search_replace', 'create_file', 'str_replace_editor'}
for p in sorted(glob.glob(os.path.join(TRAJ, TASK + '-*.json')), key=lambda x: int(x.rsplit('-', 1)[1][:-5])):
    tid = os.path.basename(p)[:-5]
    d = json.load(open(p)).get('trajectory') or {}
    writes = []
    for st in d.get('steps', []):
        for c in st.get('tool_calls') or []:
            fn = c.get('function_name') or ''
            a = json.dumps(c.get('arguments') or {})
            if SUB not in a: continue
            if fn in WR or re.search(r"cat\s*>+\s*\S*" + re.escape(SUB) + r"|apply_patch|\*\*\* (Add|Update) File: \S*" + re.escape(SUB) + r"|cp \S+ \S*" + re.escape(SUB) + r"|write_text|tee \S*" + re.escape(SUB), a):
                writes.append((st['step_id'], fn, sorted(set(m.group(0) for m in PAT.finditer(a)))))
    print(tid.rsplit('-', 1)[1], 'n_writes', len(writes), 'last', writes[-3:] if writes else None)
