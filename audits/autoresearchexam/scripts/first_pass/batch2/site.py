import json,sys
s=open(sys.argv[1]).read(); i=s.index('{'); d,_=json.JSONDecoder().raw_decode(s[i:])
names=sys.argv[2].split('|')
for t in d['tasks']:
    if t['name'] not in names: continue
    print('=====',t['name'],{k:v for k,v in t.items() if k!='models'})
    for m in t['models']:
        pts=m['points']
        p=pts[-1] if pts else {}
        print(f"{m['model']:12s} st={m.get('status')} ext={m.get('extension')} n={len(pts)} rawVal={p.get('rawValidation')} rawTest={p.get('rawTestAtBest')} val={p.get('bestValidation')} test={p.get('testAtBest')} last_s={p.get('seconds')}")
