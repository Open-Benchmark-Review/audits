import json,sys,os,collections,statistics
d=sys.argv[1]
B=("aime2025","arenahardwriting","gpqamain","gsm8k","healthbench","humaneval")
allsz=[]
for f in sorted(os.listdir(d)):
    t=json.load(open(os.path.join(d,f)))
    n=len(t)
    sp=[x for x in t if x['path'].endswith('/solve_parsed.txt') and x['path'].split('/')[1].startswith(B)]
    jm=[x for x in t if 'judgement_multi_runs' in x['path']]
    meta=[x for x in t if x['path'].endswith('judgement_gpt5_4.json')]
    sz=[x['size'] for x in sp]; allsz+=sz
    big=sum(1 for s in sz if s>2_000_000)
    print(f"{f[:-5]:48s} entries={n:5d} parsed={len(sp):3d} median={statistics.median(sz)/1e6 if sz else 0:5.2f}MB max={max(sz)/1e6 if sz else 0:6.2f}MB >2MB={big:3d} multi_run_files={len(jm)}")
allsz.sort()
print('ALL n',len(allsz),'median MB',allsz[len(allsz)//2]/1e6,'p90',allsz[int(len(allsz)*.9)]/1e6,'max',allsz[-1]/1e6,'>2MB',sum(s>2e6 for s in allsz),'>5MB',sum(s>5e6 for s in allsz))
