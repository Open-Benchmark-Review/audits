import sys,re
f=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 220
lines=open(f,encoding='utf-8',errors='replace').read().split('\n[')
subs=[l for l in lines if 'SUBMIT' in l[:40] or ' SUBMIT' in l[:60]]
print('n msgs',len(lines),'submits',len(subs))
for l in subs: print('['+l[:n].replace('\n',' '))
