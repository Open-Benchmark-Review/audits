# Search a site trace (.json.dl) for a regex in step text/output; print step idx, hour, kind, field and context.
# usage: python3 -I search_trace.py <trace.json.dl> <regex> [ctx_chars] [max_hits] [fields t,o]
import json, sys, re
src, pat = sys.argv[1], re.compile(sys.argv[2], re.I)
ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 150
mh = int(sys.argv[4]) if len(sys.argv) > 4 else 200
fields = sys.argv[5].split(',') if len(sys.argv) > 5 else ['t', 'o']
d = json.load(open(src))
n = 0
for i, s in enumerate(d['steps']):
    for fld in fields:
        v = s.get(fld)
        if not v: continue
        v = str(v)
        for m in pat.finditer(v):
            a, b = max(0, m.start() - ctx), min(len(v), m.end() + ctx)
            snip = v[a:b].replace('\n', ' | ')
            print(f"[{i}] h={s.get('h')} k={s.get('k')} {fld}: ...{snip}...")
            n += 1
            if n >= mh: sys.exit()
            break
