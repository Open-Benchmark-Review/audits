import json, subprocess, sys, os, collections, tempfile
data, mode = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "canonical")
here = os.path.dirname(os.path.abspath(__file__))
n = len(json.load(open(data)))
out = collections.Counter(); bad = []
for i in range(n):
    with tempfile.TemporaryDirectory() as d:
        try:
            p = subprocess.run([sys.executable, "-I", os.path.join(here, "he_sim.py"), data, str(i), mode],
                               capture_output=True, text=True, timeout=60, cwd=d, env={"PATH": "/usr/bin:/bin"})
            line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else json.dumps({"id": i, "result": "CRASH", "why": p.stderr[-300:]})
        except subprocess.TimeoutExpired:
            line = json.dumps({"id": i, "result": "TIMEOUT"})
    rec = json.loads(line); out[rec["result"]] += 1
    if rec["result"] != "PASS": bad.append(rec)
print(dict(out))
for b in bad: print(b)
