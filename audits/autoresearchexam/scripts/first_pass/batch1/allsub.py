import json,sys,re
tr=json.load(open(sys.argv[1])); n=int(sys.argv[2]) if len(sys.argv)>2 else 250
seen=set()
for m in tr['messages']:
    c=m['content'] if isinstance(m['content'],str) else json.dumps(m['content'])
    if m['role']=='assistant' and 'EXPERIMENT_SUMMARY' in c:
        i=c.find('EXPERIMENT_SUMMARY'); s=c[i:i+n].replace('\n',' ')
        k=s[:120]
        if k in seen: continue
        seen.add(k); print(f"[{m['sequence_number']}]",s)
