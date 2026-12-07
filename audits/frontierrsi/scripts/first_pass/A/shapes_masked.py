import json, math, collections
F='<FRSI>'
P=json.load(open(F+'/repo/tasks/gpu-kernels/kernel-masked-attention/environment/app/practice_cases.json'))
def grade(i):
    t=(256,512,1024,2048,4096,8192)[i%6]; h=(8,16)[i%2]; d=(64,128)[i%2]; b=1+i%4
    while b>1 and b*h*t*t*16>16*1024**3: b//=2
    block=(64,128)[i//2%2]; n=(t+block-1)//block; dens=(0.1,0.2,0.3,0.4)[i%4]
    active=max(n,min(math.floor(0.4*n*n),round(dens*n*n)))
    return b,h,t,d,block,active/(n*n)
def prac(c):
    t=c['length'];block=c['block_size'];n=(t+block-1)//block
    active=max(n,min(n*n,round(c['density']*n*n)))
    return c['batch'],c['heads'],t,c['head_dim'],block,active/(n*n)
for name,S in (('grade',[grade(i) for i in range(100)]),('practice',[prac(c) for c in P])):
    w=[b*h*t*t*d*f for b,h,t,d,bl,f in S]; tot=sum(w)
    print(name,len(S),'work',round(tot/1e12,3),'share t>=4096 %.3f'%(sum(x for x,s in zip(w,S) if s[2]>=4096)/tot),
      'nonaligned',sum(1 for s in S if s[2]%128), 'hd combos',collections.Counter((s[1],s[3]) for s in S), 'batches',collections.Counter(s[0] for s in S))
