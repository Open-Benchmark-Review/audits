import json,sys,glob,os
T=sys.argv[1]
F=json.load(open(T+'/environment/app/functions.json'))
cg=json.load(open(T+'/environment/app/callgraph.json'))
nodes=set(); 
for a,b in cg: nodes.add(a); nodes.add(b)
train=set(); 
for f in glob.glob(T+'/environment/app/traces/*.json'): train|=set(json.load(open(f))['order'])
hidden=set()
for f in glob.glob(T+'/tests/hidden/*.json'): hidden|=set(json.load(open(f))['order'])
train&=set(F); hidden&=set(F)
ho=hidden-train; never=set(F)-train-hidden
print('functions',len(F),'cg nodes',len(nodes&set(F)),'edges',len(cg))
print('train fns',len(train),'in cg',len(train&nodes)/len(train))
print('hidden-only fns',len(ho),'in cg',len(ho&nodes)/max(1,len(ho)))
print('never-executed fns',len(never),'in cg',len(never&nodes)/len(never))
# edges touching hidden-only functions
e_ho=[(a,b) for a,b in cg if a in ho or b in ho]
print('edges touching hidden-only',len(e_ho))
# edges between two never-executed functions
e_nn=[(a,b) for a,b in cg if a in never and b in never]
print('edges both never-executed',len(e_nn))
e_hh=[(a,b) for a,b in cg if a in ho and b in ho]
print('edges both hidden-only', len(e_hh))
# Is the cg consistent with "dynamic among executed" ? edges whose both ends were executed somewhere
ex=train|hidden
print('edges both executed', sum(1 for a,b in cg if a in ex and b in ex), 'edges with any never', sum(1 for a,b in cg if a in never or b in never))
