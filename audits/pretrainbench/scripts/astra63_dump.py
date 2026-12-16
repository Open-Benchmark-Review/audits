"""Dump a site trace (.json.dl) to readable text: one block per step with index, hour, kind.
Usage: python3 -I astra63_dump.py <trace.json.dl> <out.txt> [maxlen_t] [maxlen_o]"""
import json, sys
src, out = sys.argv[1], sys.argv[2]
mt = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
mo = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
d = json.load(open(src))
with open(out, "w") as f:
    for i, s in enumerate(d["steps"]):
        t = s.get("t") or ""
        if not isinstance(t, str): t = json.dumps(t)
        o = s.get("o") or ""
        if not isinstance(o, str): o = json.dumps(o)
        r = s.get("r")
        f.write(f"\n##### [{i}] h={s.get('h')} k={s.get('k')}\n")
        f.write(t[:mt] + ("\n...[t truncated %d]" % len(t) if len(t) > mt else "") + "\n")
        if o:
            f.write("--- out ---\n" + o[:mo] + ("\n...[o truncated %d]" % len(o) if len(o) > mo else "") + "\n")
        if r:
            f.write("--- r ---\n" + (r if isinstance(r, str) else json.dumps(r))[:2000] + "\n")
        extra = set(s) - {"h", "k", "t", "o", "r"}
        if extra: f.write("--- extra keys: %s\n" % extra)
