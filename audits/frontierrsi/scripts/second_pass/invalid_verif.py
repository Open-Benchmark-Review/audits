import json,glob,re
F='<FRSI>'
s=open(F+'/site/data.js').read(); d=json.loads(s[s.index('{'):s.rindex('}')+1])
raw={}
for t in d['tasks']:
  for m in t['models']:
    for tr in m['trials']:
      if 'id' in tr: raw[tr['id']]=tr.get('raw')
print('trial keys',list(d['tasks'][0]['models'][0]['trials'][0].keys()))
for f in sorted(glob.glob(F+'/data/tasks/kernel-*.json')):
  r=json.load(open(f)); 
  rows=[]
  for tr in r['trials']:
    v=((tr.get('phase_timing') or {}).get('verifier') or {}).get('duration_sec')
    rows.append((tr['id'].split('-')[-1],tr['model'].split('/')[-1][:10],tr['status'],round(tr['reward'] or 0,2),v))
  vs=sorted(x[4] for x in rows if x[4] and x[3]>0)
  print(f.split('/')[-1][:45], 'median verif of rewarded:',vs[len(vs)//2] if vs else None, ' zero-reward:',[(a,b,c,e) for a,b,c,dd,e in rows if dd==0])
