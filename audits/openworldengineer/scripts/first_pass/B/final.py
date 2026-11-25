import gzip,json,sys
OWE='<OWE>'
task=sys.argv[1]; n=int(sys.argv[3]) if len(sys.argv)>3 else 1500
for ma in sys.argv[2].split(','):
    m,a=ma.rsplit('-a',1)
    d=json.load(gzip.open(f'{OWE}/traj/{task}/{m}-a{int(a):02d}.json.gz'))
    last='';lastmsg=''
    for s in d['steps']:
        if s.get('m') and s['k']!='note': lastmsg=s['m']
        for c in s.get('c') or []:
            cmd=(c.get('a') or {}).get('command','')
            if 'PROGRESS' in cmd and ('cat >' in cmd or 'cat >>' in cmd or 'echo' in cmd): last=cmd
    print('=====',m,a,d['reward'],'subs:',[x['desc'][:80] for x in d['submissions']][-2:])
    print('PROG:',last[-n:].replace('\n',' '))
    print('MSG:',lastmsg[:n].replace('\n',' '))
