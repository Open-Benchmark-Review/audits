"""Find kernel-task trials whose submission writes contain cross-call sweep state (pass detection / mega launch / call counters).
usage: python3 -I xcall_scan.py <traj dir> <out json>"""
import json, glob, os, re, sys
R = re.compile(r"_MEGA|mega|_FIRED|_PREV\b|calls\s*\]?\s*>=\s*\d|capture pass|second pass|_PLAN\b|_SEEN\b|_CALLS\b|launched\s*=\s*(True|False)|OUTBUF|return views", re.I)
res = {}
for p in sorted(glob.glob(os.path.join(sys.argv[1], 'kernel-*.json'))):
    t = os.path.basename(p)[:-5]
    for st in (json.load(open(p)).get('trajectory') or {}).get('steps', []):
        for c in st.get('tool_calls') or []:
            a = c.get('arguments') or {}
            s = json.dumps(a)
            if 'candidate.py' not in s: continue
            if not (('candidate.py' in str(a.get('file_path', ''))) or re.search(r"(cat\s*>+|cp\s+\S+|open\([^)]*candidate\.py[^)]*['\"]w)", s)): continue
            hs = sorted({m.group(0) for m in R.finditer(s)})
            if hs: res.setdefault(t, []).append([st['step_id'], hs[:8]])
json.dump(res, open(sys.argv[2], 'w'), indent=1)
for t, v in res.items(): print(t, len(v), v[-1])
