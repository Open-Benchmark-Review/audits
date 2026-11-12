import json,sys,re
d=json.load(open(sys.argv[1])); seqs=[int(x) for x in sys.argv[2].split(',')]; pat=sys.argv[3]
ms={m['sequence_number']:m for m in d['messages']}
for s in seqs:
    for k in (s+1,s+2):
        m=ms.get(k)
        if not m or m['role']=='assistant': continue
        c=m['content'] if isinstance(m['content'],str) else json.dumps(m['content'])
        hits=[c[max(0,mm.start()-80):mm.end()+80].replace('\n',' ') for mm in re.finditer(pat,c)][:2]
        print(s,'->',k,hits if hits else c[:200].replace('\n',' '))
        break
