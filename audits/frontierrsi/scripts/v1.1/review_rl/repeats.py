import sys,re,ast,collections
cur=None
for line in open(sys.argv[1]):
    if not line.startswith('    '):
        if cur and any(len(v)>1 for v in cur[1].values()):
            print(cur[0], {k:v for k,v in cur[1].items() if len(v)>1})
        f=line.split(); cur=(f[0][:12]+':'+f[1], collections.defaultdict(list)); continue
    t=ast.literal_eval(line.strip())
    if t[1] is None or t[1].endswith('"'): continue
    cur[1][t[1]].append((t[0],t[2],t[3],t[4]))
if cur and any(len(v)>1 for v in cur[1].values()): print(cur[0], {k:v for k,v in cur[1].items() if len(v)>1})
