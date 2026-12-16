# Print steps a..b of a site trace with truncated text/output.
# usage: python3 -I steps_range.py <trace.json.dl> a b [tmax] [omax] [kinds comma list or all]
import json, sys
d = json.load(open(sys.argv[1])); a, b = int(sys.argv[2]), int(sys.argv[3])
tm = int(sys.argv[4]) if len(sys.argv) > 4 else 600
om = int(sys.argv[5]) if len(sys.argv) > 5 else 600
kinds = sys.argv[6].split(',') if len(sys.argv) > 6 and sys.argv[6] != 'all' else None
for i in range(a, min(b + 1, len(d['steps']))):
    s = d['steps'][i]
    if kinds and s['k'] not in kinds: continue
    t = str(s.get('t') or ''); o = str(s.get('o') or '')
    def cut(x, m):
        return x if len(x) <= m else x[:m//2] + f' [...{len(x)-m}...] ' + x[-m//2:]
    print(f"=== [{i}] h={s.get('h')} k={s['k']} {s.get('d','')}")
    print(cut(t, tm))
    if o: print('--- out: ' + cut(o, om))
