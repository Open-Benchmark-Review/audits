import json,sys,glob,os,math
# ratio of raw test to raw validation at final best-val pick; implied test F if unpenalised ratio ~ r0
rows=[]
for f in sorted(glob.glob(sys.argv[1]+'/*.json')):
    d=json.load(open(f)); sr=d['site_runs']; nm=os.path.basename(f)[:-5]
    if not sr: continue
    p=sr[0]['points'][-1]; rows.append((nm,p['rawValidation'],p['rawTestAtBest'],p['rawTestAtBest']/p['rawValidation']))
r0=max(r[3] for r in rows)
for nm,v,t,r in sorted(rows,key=lambda x:-x[3]):
    pen=min(1,r/r0); F=0.10+(1-pen)/10
    print('%-18s val %.3f test %.3f ratio %.3f  implied p %.3f  implied test F >= %.3f'%(nm,v,t,r,pen,F))
# binomial-only SD of F at 0.10 over 1536 episodes, and with per-draw spread of Fable's validation draws
sd_b=math.sqrt(.1*.9/1536); d=[0.1133,0.0820,0.0703]; m=sum(d)/3; sd_draw=math.sqrt(sum((x-m)**2 for x in d)/2)
print('binomial SD %.4f; Fable per-draw SD %.4f -> panel SD %.4f; diff of two panels SD %.4f'%(sd_b,sd_draw,sd_draw/math.sqrt(3),sd_draw/math.sqrt(3)*math.sqrt(2)))
d=[0.1172,0.0762,0.0762]; m=sum(d)/3; s=math.sqrt(sum((x-m)**2 for x in d)/2); print('Astra per-draw SD %.4f panel %.4f'%(s,s/math.sqrt(3)))
