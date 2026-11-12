import json,sys,os
run=sys.argv[1]; d=json.load(open(run)); tf=os.path.normpath(os.path.join(os.path.dirname(run),'..','..','..',d['trajectory_file']))
if not os.path.exists(tf): tf=os.path.normpath(os.path.join(os.path.dirname(run),'..','..','..',d['trajectory_file']))
t=json.load(open(tf)); ms={m.get('sequence_number'):m for m in t['messages']}
lim=int(os.environ.get('LIM','3000'))
for s in sys.argv[2:]:
    m=ms.get(int(s)); c=m.get('content') if m else None
    if not isinstance(c,str): c=json.dumps(c)
    print('----[%s] %s'%(s,m.get('role') if m else None)); print(c[:lim])
