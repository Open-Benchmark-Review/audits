import json,sys
F='<FRSI>'
s=open(F+'/site/data.js').read(); d=json.loads(s[s.index('{'):s.rindex('}')+1])
def sc(raw,best,direction):
  x=(raw-0.9*best)/(0.1*best) if direction=='maximize' else (best/0.9-raw)/(best/0.9-best)
  return min(1,max(0,x))
for t in d['tasks']:
  if t['id'] not in sys.argv[1:]: continue
  best=t['best_raw'];dr=t['direction']
  raws=[(m['name'] if 'name' in m else m.get('model'),i,tr['raw'],tr['reward'],tr['status']) for m in t['models'] for i,tr in enumerate(t['trials'] if False else m['trials'])]
  window=[r for r in raws if r[2] is not None and sc(r[2],best,dr)==0]
  invalid=[r for r in raws if r[2] is None]
  mism=[r for r in raws if r[2] is not None and abs(sc(r[2],best,dr)-r[3])>1e-9]
  valid=sorted([r[2] for r in raws if r[2] is not None], reverse=(dr=='maximize'))
  print(t['id'],'best',best,'zero_at',best/0.9 if dr=='minimize' else 0.9*best,'n_zero_window',len(window),'n_invalid',len(invalid),'mismatch',mism)
  print('  sorted valid raws:',[round(v,4) for v in valid[:6]],'... gap best->2nd %.2f%%'%(100*abs(valid[1]-valid[0])/valid[0]))
  # reward if anchor removed (next best valid)
  b2=valid[1]
  alt={}
  for r in raws:
    alt.setdefault(r[0],[]).append(0 if r[2] is None else sc(r[2],b2,dr))
  cur={}
  for r in raws: cur.setdefault(r[0],[]).append(r[3])
  print('  avg now / if 2nd-best were anchor:',{k:(round(sum(cur[k])/2,3),round(sum(v)/2,3)) for k,v in alt.items()})
