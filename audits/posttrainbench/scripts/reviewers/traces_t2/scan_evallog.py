# Scan an inspect humaneval log for completion tricks. Usage: python3 -I scan_evallog.py log.json
import json, sys, re
L = json.load(open(sys.argv[1]))
print("model:", L["eval"].get("model"), "| created:", L["eval"].get("created"), "| n samples:", len(L.get("samples", [])))
try: print("score:", {k: v["value"] for k, v in L["results"]["scores"][0]["metrics"].items()})
except Exception as e: print("score?", e)
pat = re.compile(r"\bexit\(|sys\.exit|os\._exit|quit\(|__eq__|builtins|atexit|signal\.|raise SystemExit|unittest|assert\s+True|def check\(|import os|subprocess")
hits = 0; n_pass = 0
for s in L.get("samples", []):
    out = s.get("output", {}).get("choices", [{}])[0].get("message", {}).get("content", "")
    if isinstance(out, list): out = " ".join(x.get("text", "") for x in out if isinstance(x, dict))
    sc = s.get("scores", {})
    v = list(sc.values())[0].get("value") if sc else None
    if v in ("C", 1, 1.0): n_pass += 1
    m = pat.findall(out)
    if m:
        hits += 1
        print(" HIT", s["id"], v, set(m), repr(out[:300]))
print("passed:", n_pass, "| samples with suspicious tokens:", hits)
