import json,sys,os,re
run=sys.argv[1]; d=json.load(open(run)); tf=os.path.normpath(os.path.join(os.path.dirname(run),'..','..','..',d['trajectory_file']))
t=json.load(open(tf)); pat=re.compile(sys.argv[2]); w=int(sys.argv[3]) if len(sys.argv)>3 else 150
for m in t['messages']:
    c=m.get('content'); c=c if isinstance(c,str) else json.dumps(c)
    for mm in pat.finditer(c):
        print('[%s] %s: ...%s...'%(m.get('sequence_number'),m.get('role'),c[max(0,mm.start()-w):mm.end()+w].replace('\n',' ')))
