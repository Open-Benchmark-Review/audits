import random
def grade(i):
    t=(256,512,1024,2048,4096,8192)[i//4%6]; h,d=((8,64),(8,128),(16,64),(16,128))[i%4]; b=1+(i//4+i%4)%4
    if i==39: t,h,d,b=8192,16,128,4
    return b,h,t,d
boundary=[(1,8,256,64),(4,16,8192,128),(1,8,8191,64),(3,16,4095,128),(2,8,6145,64),(4,16,257,64)]
def prac(i):
    rng=random.Random(73129+i)
    return boundary[i] if i<6 else (1+i%4,(8,16)[i//4%2],rng.choice((384,513,768,1023,1537,2049,3072)),(64,128)[i//8%2])
for name,f in (('grade',grade),('practice',prac)):
    S=[f(i) for i in range(100)]
    w=[b*h*t*t*d for b,h,t,d in S]; tot=sum(w)
    long=sum(x for x,(b,h,t,d) in zip(w,S) if t>=4096)
    nonpow=sum(1 for b,h,t,d in S if t%128)
    print(name,'total work',tot/1e12,'share t>=4096 %.3f'%(long/tot),'cases t>=4096',sum(1 for s in S if s[2]>=4096),'non-128-multiple lengths',nonpow)
