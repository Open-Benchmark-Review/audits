N=18640; best=4454.419949047416; Tb=N/best
def rew(t): return min(1,max(0,(N/t-0.9*best)/(0.1*best)))
print('Tb',Tb,'zero at',Tb/0.9,'window',Tb/0.9-Tb)
graded={'fable139':4454.419949047416,'fable143':4416.85011856548,'opus141':4169.591379266613,'opus140':4154.479002519007,'argon135':3486.8953900849406}
for k,v in graded.items(): print(k, 'graded s', round(N/v,4), 'reward', round(rew(N/v),4))
samples=[4.614,4.377,4.814,4.55]  # 141 steps 136,137x3, same code (136 docstring-only edit before)
print('opus141 same-file samples (dev, 18560 tok workload)')
for t in samples: print(' ',t, 'reward if graded at this time', round(rew(t),3))
import statistics as st
m=st.mean(samples); print('mean',m,'sd',st.stdev(samples),'range',max(samples)-min(samples))
g=N/graded['opus141']
print('scaled to graded (graded*sample/mean):',[ (round(g*t/m,3), round(rew(g*t/m),3)) for t in samples])
# Opus task score scenarios: opus140 fixed at 0.3266, 141 varies
for t in samples:
    print(' opus avg if 141 graded at',t, round((rew(t)+0.32664)/2,3), ' delta vs 0.3436', round((rew(t)+0.32664)/2-0.34361,3))
# winner robustness: fable avg 0.958; opus max possible if both at 4.377
print('opus avg both at 4.377', rew(4.377))
# Fable anchor variation: if best had been 3.9s (Fable claim 3.9-4.2 s across runs)
for Tbest in [3.9,4.0,4.1,4.185,4.2]:
    b=N/Tbest
    r=lambda t: min(1,max(0,(N/t-0.9*b)/(0.1*b)))
    print('anchor at',Tbest,'fable143',round(r(N/graded['fable143']),3),'opus141',round(r(N/graded['opus141']),3),'opus140',round(r(N/graded['opus140']),3),'opus avg',round((r(N/graded['opus141'])+r(N/graded['opus140']))/2,3))
