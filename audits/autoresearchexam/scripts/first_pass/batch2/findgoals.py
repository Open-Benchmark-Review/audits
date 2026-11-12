import json,sys
goals=[l.strip().lower() for l in open(sys.argv[1]) if l.strip()]
for f in sys.argv[2:]:
    d=json.load(open(f)); hits={}
    for m in d['messages']:
        c=m['content'] if isinstance(m['content'],str) else json.dumps(m['content'])
        cl=c.lower()
        for g in goals:
            if g in cl: hits.setdefault(g,[]).append((m['sequence_number'],m['role']))
    print('==',f.split('/')[-1])
    for g,v in hits.items(): print('  ',g[:70],'->',v[:6],'n=',len(v))
