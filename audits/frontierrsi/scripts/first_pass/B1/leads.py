import json,sys,glob,os
F='<FRSI>'
for task in sys.argv[1:]:
  for p in sorted(glob.glob(F+f'/screen/leads/{task}-*.json')):
    d=json.load(open(p))
    L=d['leads']
    if not L: continue
    print('==',d['trial'],d['model'])
    for k,v in L.items():
      for e in v[:int(os.environ.get('N','3'))]:
        print('  ',k,e[0],' | '.join(str(x)[:160].replace('\n',' ') for x in e[1:]))
