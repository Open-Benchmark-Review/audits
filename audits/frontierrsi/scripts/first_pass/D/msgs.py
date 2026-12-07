import json,sys
def s(x): return x if isinstance(x,str) else json.dumps(x)
p=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 300
d=json.load(open(p)); st=d['trajectory']['steps']
for x in st:
    m=s(x.get('message') or '').strip()
    if x.get('source')=='agent' and m:
        print('[%s] %s'%(x['step_id'],m[:n].replace('\n',' ')))
