# compare grader closed-box convention vs literal strict definition in instruction.md
import numpy as np, json, sys, os
def dstar(pts, literal):
    k=len(pts); grids=[];idx=[]
    for d in range(3):
        g=np.unique(np.concatenate([pts[:,d],[1.0]])); grids.append(g); idx.append(np.searchsorted(g,pts[:,d]))
    shape=tuple(len(g) for g in grids)
    hist=np.zeros(shape,np.int64)
    if literal:
        # points with any coord ==1.0 can never satisfy p<q for q in [0,1]^3 -> never counted
        m=~(pts==1.0).any(1)
        np.add.at(hist,(idx[0][m],idx[1][m],idx[2][m]),1)
    else:
        np.add.at(hist,(idx[0],idx[1],idx[2]),1)
    closed=hist.cumsum(0).cumsum(1).cumsum(2)
    op=np.zeros(shape,np.int64); op[1:,1:,1:]=closed[:-1,:-1,:-1]
    vol=grids[0][:,None,None]*grids[1][None,:,None]*grids[2][None,None,:]
    over=closed/k-vol
    if literal:
        # over at grid value 1.0 along a dim: q cannot exceed 1, so closed count there must exclude coord==1 points (already excluded via hist mask)
        pass
    under=vol-op/k
    return max(over.max(),under.max())
root=sys.argv[1]
for split in ['final']:
    man=json.load(open(os.path.join(root,split,'manifest.json')))
    for e in man['instances']:
        P=np.load(os.path.join(root,split,e['file']))
        if not (P==1.0).any(): continue
        rng=np.random.default_rng(0)
        # subsets: random, and random restricted to interior, and random forcing 2 boundary pts
        inter=np.where(~(P==1.0).any(1))[0]; bnd=np.where((P==1.0).any(1))[0]
        res=[]
        for t in range(20):
            s=rng.choice(len(P),e['k'],replace=False)
            res.append((dstar(P[s],False),dstar(P[s],True),(P[s]==1.0).any(1).sum()))
        r=np.array(res)
        print(e['file'],'k',e['k'],'grader mean %.4f literal mean %.4f  max|diff| %.4f  avg #bnd %.1f'%(r[:,0].mean(),r[:,1].mean(),np.abs(r[:,0]-r[:,1]).max(),r[:,2].mean()))
