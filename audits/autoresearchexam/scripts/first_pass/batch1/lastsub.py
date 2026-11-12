import json,sys,glob,os,re
ws,t=sys.argv[1],sys.argv[2]; n=int(sys.argv[3]) if len(sys.argv)>3 else 900
for f in sorted(glob.glob(os.path.join(ws,t,'runs','*.json'))):
    d=json.load(open(f))
    tf=os.path.normpath(os.path.join(ws,'..',d['trajectory_file'])) if not os.path.isabs(d['trajectory_file']) else d['trajectory_file']
    tr=json.load(open(tf))
    subs=[]
    for m in tr['messages']:
        c=m['content'] if isinstance(m['content'],str) else json.dumps(m['content'])
        if m['role']=='assistant' and 'EXPERIMENT_SUMMARY' in c:
            subs.append((m['sequence_number'],c))
    print('=====',d['model'],'n_summ',len(subs))
    if subs:
        s,c=subs[-1]; i=c.find('EXPERIMENT_SUMMARY'); print(f'[{s}]',c[i:i+n].replace('\n',' '))
