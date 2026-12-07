import json,sys
F='<FRSI>'
src=open(F+'/site/data.js').read(); d=json.loads(src[src.index('{'):src.rstrip().rstrip(';').rindex('}')+1])
for tid in sys.argv[1:]:
    t=[x for x in d['tasks'] if x['id']==tid][0]
    print('==',tid,t['metric'],t['direction'],'best',t['best_raw'],t['best_model'],'nop',t['nop'])
    for m in t['models']:
        print(' %-20s avg=%.3f'%(m.get('name',m.get('model')),m.get('avg',-1)), [(round(tr['raw'],5) if tr['raw'] is not None else None, round(tr['reward'],4), tr['status']) for tr in m['trials']], {k:v for k,v in m.items() if k not in('trials',)} if False else '')
