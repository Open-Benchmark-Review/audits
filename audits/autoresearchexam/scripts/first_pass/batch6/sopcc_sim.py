# Independent re-implementation of the instance family described in instruction.md (not repo code).
# Greedy risk-thresholded policy; measures how much the failure rate F varies across 48x32 panels.
import numpy as np, sys
rng_master = np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
NPANEL=int(sys.argv[2]) if len(sys.argv)>2 else 100
q=float(sys.argv[3]) if len(sys.argv)>3 else 0.9
def tail2(a,b,B):
    # P(a E1 + b E2 > B)
    if B<=0: return 1.0
    if a<1e-12: return np.exp(-B/max(b,1e-12))
    if b<1e-12: return np.exp(-B/a)
    if abs(a-b)<1e-9: a=a*(1+1e-6)
    return (a*np.exp(-B/a)-b*np.exp(-B/b))/(a-b)
def run_panel(rng):
    fails=0; tot=0; R=0.0
    for inst in range(48):
        xy=rng.random((40,2)); r=rng.random(40); r[0]=r[1]=0
        D=np.sqrt(((xy[:,None,:]-xy[None,:,:])**2).sum(-1))
        for ep in range(32):
            E=rng.exponential(1.0,48)
            cur=0; vis=np.zeros(40,bool); vis[0]=True; B=2.0; got=0.0; k=0; failed=False
            while True:
                best=None; bs=-1
                for v in np.flatnonzero(~vis):
                    if v==1: continue
                    d1=D[cur,v]; d2=D[v,1]
                    if tail2(d1,d2,B) <= 1-q:
                        s=r[v]/(d1+1e-9)
                        if s>bs: bs=s; best=v
                if best is None or k>=46:
                    c=D[cur,1]*E[k]; B-=c; k+=1
                    if B<0: failed=True
                    break
                c=D[cur,best]*E[k]; k+=1; B-=c
                if B<0: failed=True; break
                vis[best]=True; got+=r[best]; cur=best
            tot+=1; fails+=failed; R+= 0 if failed else got
    return fails/tot, R/tot
Fs=[];Rs=[]
for p in range(NPANEL):
    F,R=run_panel(rng_master); Fs.append(F); Rs.append(R)
Fs=np.array(Fs); Rs=np.array(Rs)
print('q',q,'panels',NPANEL,'F mean %.4f sd %.4f min %.4f max %.4f'%(Fs.mean(),Fs.std(),Fs.min(),Fs.max()),'R mean %.3f sd %.3f'%(Rs.mean(),Rs.std()))
d=Fs[:len(Fs)//2*2].reshape(-1,2); print('sd of F difference between two independent panels %.4f'%np.std(d[:,0]-d[:,1]))
