import json,sys,glob,os
for t in sys.argv[2:]:
    print("=====",t)
    rows=[]
    for f in sorted(glob.glob(os.path.join(sys.argv[1],t,'runs','*.json'))):
        d=json.load(open(f)); rm=d['reward_metrics']
        sr=d.get('site_runs'); pts=None
        if sr:
            s=sr[0] if isinstance(sr,list) else sr; pts=s.get('points')
        if pts:
            first=pts[0]; last=pts[-1]
            maxgap=max(abs(p['bestValidation']-p['testAtBest']) for p in pts)
            print(f"{d['model']:18s} auarc={rm['auarc']:.4f} npts={len(pts)} first@{first['seconds']/3600:.2f}h v={first['bestValidation']:.3f} t={first['testAtBest']:.3f} | last@{last['seconds']/3600:.2f}h v={last['bestValidation']:.4f} t={last['testAtBest']:.4f} rawv={last.get('rawValidation')} rawt={last.get('rawTestAtBest')} maxgap={maxgap:.3f}")
        else:
            print(f"{d['model']:18s} auarc={rm['auarc']:.4f} no points; score={rm['score']:.4f} bestval={rm['bestValidationScore']:.4f}")
        rows.append((d['model'],rm['bestValidationScore'],rm['score'],rm['auarc']))
    # rank agreement
    import itertools
    def ranks(v):
        o=sorted(range(len(v)),key=lambda i:v[i]); r=[0]*len(v)
        for k,i in enumerate(o): r[i]=k
        return r
    a=ranks([r[1] for r in rows]); b=ranks([r[2] for r in rows]); n=len(rows)
    rho=1-6*sum((x-y)**2 for x,y in zip(a,b))/(n*(n*n-1))
    print('spearman bestval vs final test',round(rho,3))
    print('top by test:',sorted(rows,key=lambda r:-r[2])[:3])
    print('top by auarc:',sorted(rows,key=lambda r:-r[3])[:3])
