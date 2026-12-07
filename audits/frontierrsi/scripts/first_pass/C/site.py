import json,sys,re
F='<FRSI>'
s=open(F+'/site/data.js').read()
i=s.index('{')
# try strip window.FRSI =
j=s.rindex('}')
d=json.loads(s[i:j+1])
for t in d['tasks']:
    if t['id'] in sys.argv[1:]:
        print('=== ',t['id'],{k:v for k,v in t.items() if k!='models'})
        for m in t['models']:
            print('  ',m.get('model') or m.get('name'),m.get('harness'),m.get('effort'),'avg',m.get('avg'),[ (x.get('reward'),x.get('raw'),x.get('status')) for x in m['trials']], {k:v for k,v in m.items() if k not in ('trials','model','name','harness','effort','avg')})
