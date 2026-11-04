# Print a workspace file (or sha256 of it). Usage: python3 -I wsfile.py workspace.json path [--hash]
import json, sys, hashlib
v = json.load(open(sys.argv[1]))
for f in v["files"]:
    if f["path"] == sys.argv[2]:
        t = f.get("text")
        if t is None: print("NOT INLINED"); break
        if "--hash" in sys.argv: print(hashlib.sha256(t.encode()).hexdigest()[:16], sys.argv[2])
        else: print(t)
        break
else:
    print("MISSING", sys.argv[2])
