import json,sys
s=open(sys.argv[1]).read(); s=s[s.index('{'):s.rstrip().rstrip(';').rindex('}')+1]
d=json.loads(s)
for t in d['tasks']:
    if t['id'] in sys.argv[2:]:
        print('==',t['id'],t.get('metric'),t.get('direction'),'best',t.get('best_raw'),t.get('best_model'),'nop',t.get('nop'))
        for m in t['models']:
            print('  ',m.get('name') or m.get('model'), m.get('avg'), [(x.get('reward'),x.get('raw'),x.get('status')) for x in m['trials']])
