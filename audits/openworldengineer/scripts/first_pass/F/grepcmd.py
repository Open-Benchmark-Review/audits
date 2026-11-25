import gzip, json, glob, re, sys, os
task, pat = sys.argv[1], re.compile(sys.argv[2])
for f in sorted(glob.glob(f'traj/{task}/*.json.gz')):
    d = json.load(gzip.open(f)); hits = []
    for s in d['steps']:
        for c in s.get('c') or []:
            if c['f'] != 'bash': continue
            cmd = str((c.get('a') or {}).get('command', ''))
            m = pat.search(cmd)
            if m: hits.append(f"[{s['n']}] {cmd[max(0,m.start()-60):m.end()+80]!r} -> {str(c.get('o',''))[:120]!r}")
    if hits:
        print(os.path.basename(f), d['reward']); print('\n'.join('   '+h for h in hits[:4]))
