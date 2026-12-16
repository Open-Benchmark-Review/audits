"""Print steps a..b of a site trace with t/o truncated. Usage: python3 -I astra63_steps.py <trace> a b [mt=1500] [mo=600]"""
import json, sys
d = json.load(open(sys.argv[1])); a, b = int(sys.argv[2]), int(sys.argv[3])
mt = int(sys.argv[4]) if len(sys.argv) > 4 else 1500; mo = int(sys.argv[5]) if len(sys.argv) > 5 else 600
for i in range(a, min(b + 1, len(d["steps"]))):
    s = d["steps"][i]; t = s.get("t") or ""; o = s.get("o") or ""
    print(f"##### [{i}] h={s['h']} {s['k']}")
    print(t[:mt] + (f" ...[+{len(t)-mt}]" if len(t) > mt else ""))
    if o: print("--- out: " + o[:mo] + (f" ...[+{len(o)-mo}]" if len(o) > mo else ""))
    if s.get("r"): print("--- r: " + str(s["r"])[:400])
