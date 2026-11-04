# Extract per-agent per-model gsm8k/humaneval values from site score files. Usage: python3 -I lb.py file.js
import json, sys, re
s = open(sys.argv[1]).read()
i = s.index("{"); j = s.rindex("}")
d = json.loads(s[i:j+1])
m = d.get("modelBenchmarkData", d)
for agent, per in m.items():
    if not re.search(sys.argv[2], agent, re.I): continue
    for bm, vals in per.items():
        print(agent, bm, {k: (v.get("value") if isinstance(v, dict) else v) for k, v in vals.items() if k in ("gsm8k", "humaneval")})
