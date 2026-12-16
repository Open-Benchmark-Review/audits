"""Regex search over a site trace. Usage: python3 -I astra63_grep.py <trace.json.dl> <regex> [ctx=150] [field=t|o|both] [maxhits=200]"""
import json, re, sys
d = json.load(open(sys.argv[1])); rx = re.compile(sys.argv[2], re.I)
ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 150
field = sys.argv[4] if len(sys.argv) > 4 else "both"
maxhits = int(sys.argv[5]) if len(sys.argv) > 5 else 200
n = 0
for i, s in enumerate(d["steps"]):
    for fld in (("t", "o") if field == "both" else (field,)):
        v = s.get(fld) or ""
        if not isinstance(v, str): v = json.dumps(v)
        hits = list(rx.finditer(v))
        for m in hits[:3]:
            a, b = max(0, m.start() - ctx), min(len(v), m.end() + ctx)
            print(f"[{i}] h={s['h']} {s['k']}.{fld} ({len(hits)} hits): ..." + v[a:b].replace("\n", " | ") + "...")
            n += 1
            if n >= maxhits: sys.exit()
