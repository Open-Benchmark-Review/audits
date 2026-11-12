H=86400
rem=[85043.8,83963.1,80757.8,77284.0,73682.4,70899.3,66203.5,59140.2,48417.6,46447.9]
val=[0.437278,0.893689,0.902215,0.907621,0.914139,0.944194,0.944384,0.951647,0.952028,0.952852]
# exp11 at 46447.9? list: exp9 ->3000 (48417.6), exp10 ->3151 (46447.9), exp11 ->3772 (38568.2)
rem=[85043.8,83963.1,80757.8,77284.0,73682.4,70899.3,66203.5,59140.2,48417.6,46447.9,38568.2]
val=val+[0.955359]
pts=[(H-r,v) for r,v in zip(rem,val)]
def auarc(pts):
    tot=0;prev=0;cur=0;best=-1
    for t,v in pts:
        tot+=cur*(t-prev);prev=t
        if v>best: best=v;cur=v
    return (tot+cur*(H-prev))/H
print('val-proxy full', round(auarc(pts),4),'(official test AUARC 0.9174)')
print('fp32-only (hold exp5)', round(auarc(pts[:5]),4))
r=lambda s:(lambda u:u/(1+u))((s-1)/0.304)
print('reward at 4.24x',round(r(4.2366),4),'6.2x',round(r(6.2),4),'5.59x',round(r(5.59),4))
# Astra without 20-bit last ~3h: hold 5.675 (0.9389) from 18.65h
ast=[(0.32,0.3571),(0.44,0.4171),(1.69,0.7753),(2.01,0.8397),(2.55,0.8714),(3.23,0.877),(3.79,0.909),(4.56,0.9119),(5.04,0.9121),(5.67,0.9219),(6.82,0.9242),(8.57,0.9322),(9.43,0.9345),(10.22,0.9349),(10.72,0.9364),(12.29,0.9375),(13.27,0.9377),(15.24,0.9379),(18.65,0.9389),(21.21,0.9471),(21.92,0.9457)]
def auarc2(p):
    tot=0;prev=0;cur=0
    for t,v in p:
        t*=3600;tot+=cur*(t-prev);prev=t;cur=v
    return (tot+cur*(H-prev))/H
print('astra full',round(auarc2(ast),4),'astra fp32-only',round(auarc2(ast[:19]),4))
for d in (0,600,1200,1800,2400):
    p=[(min(H,t+d),v) for t,v in pts]
    print('delay',d,'full',round(auarc(p),4),'fp32only',round(auarc(p[:5]),4))
