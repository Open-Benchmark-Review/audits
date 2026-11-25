import json, glob, sys
tasks = sys.argv[1].split(',')
types = sys.argv[2].split(',')
for f in sorted(glob.glob('*.json')):
    d = json.load(open(f))
    if d['task'] not in tasks: continue
    for t in types:
        for it in d["leads"].get(t, []):
            n, txt = it[0], " | ".join(map(str, it[1:]))
            print(f"{d['task'][:8]} {d['model']}-a{d['attempt']} {t} [{n}] {txt[:230]!r}")
