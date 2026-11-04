# usage: python3 -I ws.py workspace.json [pattern-regex for paths to print] [maxchars]
import json,sys,re
w=json.load(open(sys.argv[1])); pat=re.compile(sys.argv[2]) if len(sys.argv)>2 else None; M=int(sys.argv[3]) if len(sys.argv)>3 else 6000
for f in w['files']:
    if pat and pat.search(f['path']) and f.get('text') is not None:
        t=f['text']; print(f"##### {f['path']} ({f['size']})"); print(t[:M] + ('...[trunc]' if len(t)>M else ''))
    elif not pat: print(f['path'],f['size'],f['inlined'])
