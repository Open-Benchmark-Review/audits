import json,sys,glob,os,statistics as st,math
r=[]
for f in sorted(glob.glob(sys.argv[1]+'/*.json')):
  d=json.load(open(f)); sr=d['site_runs']
  if not sr: continue
  seen=set()
  for p in sr[0]['points']:
    k=(p.get('rawValidation'),p.get('rawTestAtBest'))
    if k in seen: continue
    seen.add(k)
    v,t=k
    if v and t and v>0 and t>0: r.append(math.log(t/v))
print('n distinct (val,test) pairs',len(r),'mean log(test/val)=%.3f sd=%.3f'%(st.mean(r),st.stdev(r)))
