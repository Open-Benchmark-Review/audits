best=624.815046349795; z=best/0.9
r=lambda x: min(1,max(0,(z-x)/(z-best)))
print('zero point %.2f'%z)
for name,raw in [('Sol416 dev',667.17),('Astra419 dev',638.61)]:
  for adj in (-0.01,0,0.01,0.044):
    print(name,'adj %+.1f%%'%(adj*100),round(r(raw*(1+adj)),3))
sol=(1.0+r(667.17))/2; ast=(0.5878509193738739+r(638.61))/2
print('if valid at dev raw: Sol avg %.3f, Astra avg %.3f, Opus 0.262'%(sol,ast))
