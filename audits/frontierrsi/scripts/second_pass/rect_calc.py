import statistics as st, itertools
modal={'59':0.5778560042381287,'61':0.5906239748001099,'63':0.5816959738731384,'71':0.5805439949035645,'75':0.5785279870033264,'76':0.5845119953155518}
thunder={'64':0.5809280276298523,'70':0.5789120197296143,'72':0.5825279951095581,'73':0.581824004650116}
m=st.mean(modal.values()); t=st.mean(thunder.values())
print('torch_mm practice baseline: modal mean %.5f (n=%d, range %.5f-%.5f, %.2f%%), thunder mean %.5f (n=%d, range %.5f-%.5f, %.2f%%), modal/thunder-1 = %+.2f%%'%(
 m,len(modal),min(modal.values()),max(modal.values()),(max(modal.values())/min(modal.values())-1)*100,
 t,len(thunder),min(thunder.values()),max(thunder.values()),(max(thunder.values())/min(thunder.values())-1)*100,(m/t-1)*100))
allv=list(modal.values())+list(thunder.values())
print('all 10 identical-plan containers: range %.2f%%, sd %.2f%%'%((max(allv)/min(allv)-1)*100, st.pstdev(allv)/st.mean(allv)*100))
med=lambda d: st.median(d.values())
print('medians modal %.5f thunder %.5f diff %+.2f%%'%(med(modal),med(thunder),(med(modal)/med(thunder)-1)*100))
# graded
best=3.3855679035186768
def r(x): return min(1,max(0,(best/0.9-x)/(best/0.9-best)))
raw={'Sol':[3.4104959964752197,3.3855679035186768],'Astra':[3.3896000385284424,3.4324159622192383],'Opus':[3.441823959350586,3.396928071975708],
'Muse':[3.466304063796997,3.4118399620056152],'Argon':[3.459455966949463,3.4311680793762207],'Carbon':[3.4133119583129883,3.4938879013061523],
'Fable':[3.546015977859497,3.503200054168701],'Grok':[3.5392959117889404,3.5274879932403564],'Kimi':[3.573791980743408,3.5646400451660156]}
for k,v in raw.items(): print('%-6s'%k,[round(r(x),3) for x in v],round(sum(map(r,v))/2,3))
# margins
avg=lambda v: sum(map(r,v))/2
for a,b in [('Sol','Astra'),('Sol','Opus')]:
  lo,hi=1.0,1.03
  for _ in range(60):
    s=(lo+hi)/2
    if avg([x*s for x in raw[a]])>avg(raw[b]): lo=s
    else: hi=s
  print('%s both trials slower by %.3f%% ties %s (best fixed)'%(a,(lo-1)*100,b))
# single trial shift: Sol's best trial (anchor) slower -> best changes too; recompute with re-anchoring
def scores(rw):
  b=min(x for v in rw.values() for x in v)
  rr=lambda x: min(1,max(0,(b/0.9-x)/(b/0.9-b)))
  return {k:sum(map(rr,v))/2 for k,v in rw.items()}
for pct in [0.25,0.5,0.75,1.0]:
  rw={k:list(v) for k,v in raw.items()}; rw['Sol'][1]*=1+pct/100
  s=scores(rw); w=max(s,key=s.get); print('anchor (Sol 62) +%.2f%% -> winner %s %s'%(pct,w,{k:round(v,3) for k,v in sorted(s.items(),key=lambda x:-x[1])[:3]}))
# check provider-normalization claim from first pass
modal_ids={'Opus':[0,1],'Astra':[1],'Muse':[1],'Argon':[0],'Fable':[0],'Kimi':[0,1]}
rw={k:list(v) for k,v in raw.items()}
for k,idx in modal_ids.items():
  for i in idx: rw[k][i]/=1.0123
s=scores(rw); print('first-pass normalization (modal/1.0123):',{k:round(v,3) for k,v in sorted(s.items(),key=lambda x:-x[1])[:4]})
