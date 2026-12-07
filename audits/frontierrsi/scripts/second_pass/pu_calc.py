best=2.9314239025115967
def r(x,b=best): return min(1,max(0,(b/0.9-x)/(b/0.9-b)))
O=[3.001215934753418,2.9839680194854736]; Fb=[2.984895944595337,3.025376081466675]
print('Opus',[round(r(x),4) for x in O],sum(r(x) for x in O)/2)
print('Fable',[round(r(x),4) for x in Fb],sum(r(x) for x in Fb)/2)
# uniform scale s on Fable to tie
import math
lo,hi=0.98,1.0
for _ in range(60):
  m=(lo+hi)/2
  if sum(r(x*m) for x in Fb)/2 > sum(r(x) for x in O)/2: lo=m
  else: hi=m
print('Fable uniform speedup to tie: %.3f%%'%((1-lo)*100))
# Opus slower to tie
lo,hi=1.0,1.02
for _ in range(60):
  m=(lo+hi)/2
  if sum(r(x*m) for x in O)/2 < sum(r(x) for x in Fb)/2: hi=m
  else: lo=m
print('Opus uniform slowdown to tie: %.3f%%'%((lo-1)*100))
# single-trial shift needed
for i in range(2):
  lo,hi=0.95,1.0
  for _ in range(60):
    m=(lo+hi)/2; f=list(Fb); f[i]*=m
    if sum(r(x) for x in f)/2 > sum(r(x) for x in O)/2: lo=m
    else: hi=m
  print('Fable trial',i,'alone speedup to tie: %.3f%%'%((1-lo)*100))
for i in range(2):
  lo,hi=1.0,1.05
  for _ in range(60):
    m=(lo+hi)/2; o=list(O); o[i]*=m
    if sum(r(x) for x in o)/2 < sum(r(x) for x in Fb)/2: hi=m
    else: lo=m
  print('Opus trial',i,'alone slowdown to tie: %.3f%%'%((lo-1)*100))
