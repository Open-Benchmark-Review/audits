import json,gzip,re,sys
OWE='<OWE>'
d=json.load(gzip.open(OWE+'/traj/%s/%s.json.gz'%(sys.argv[1],sys.argv[2])))
rx=re.compile(sys.argv[3]); W=int(sys.argv[4]) if len(sys.argv)>4 else 250; N=int(sys.argv[5]) if len(sys.argv)>5 else 8
hits=[]
for s in d['steps']:
    parts=[('M',s.get('m') or ''),('R',s.get('r') or '')]+[('C',json.dumps(c.get('a'))+' => '+str(c.get('o'))) for c in (s.get('c') or [])]
    for k,t in parts:
        m=rx.search(t)
        if m: hits.append((s['n'],round(s['t']/3600,2),k,t[max(0,m.start()-W):m.end()+W].replace('\\n','\n').replace('\n',' ')))
sel=hits if len(sys.argv)<7 else hits[-N:]
for h in (hits[:N] if len(sys.argv)<7 else hits[-N:]): print(h,'\n')
