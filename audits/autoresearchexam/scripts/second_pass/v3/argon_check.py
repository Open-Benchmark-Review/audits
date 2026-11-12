import json,re,sys,os,glob
web,ws=sys.argv[1],sys.argv[2]
H=86400
site_s=open(web+'/site-data.js').read(); site,_=json.JSONDecoder().raw_decode(site_s[site_s.index('{'):])
tasks=site['tasks']
def L(var,f):
    s=open(web+'/'+f).read(); m=re.search('const '+var+'=',s); d,_=json.JSONDecoder().raw_decode(s[m.end():]); return d['runs']
A=L('ARGON_LIVE','argon-live-data.js'); O=L('OPUS_LIVE','live-leaderboard.js')
def auarc(p):
    tot=0;prev=0;cur=0
    for q in p: tot+=cur*(q['seconds']-prev);prev=q['seconds'];cur=q['value']
    return (tot+cur*(H-prev))/H
# map task name -> ws dir via task-catalog? try matching by slug in sourceFile
slugs=[os.path.basename(p) for p in glob.glob(ws+'/*')]
for k,t in enumerate(tasks):
    slug=None
    for m in t.get('models',[]):
        sf=json.dumps(m)
        for s in slugs:
            if s+'.md' in sf: slug=s
    off={}
    for nm,f in (('argon','argon.json'),('opus','opus-5-5.json')):
        try: off[nm]=json.load(open(f'{ws}/{slug}/runs/{f}'))['reward_metrics']['auarc']
        except Exception: off[nm]=None
    fa=lambda x: 'NA' if x is None else '%.3f'%x
    print('%-45s argonLive %.3f off %s | opusLive %.3f off %s'%(t['name'][:45],auarc(A[k]['points']),fa(off['argon']),auarc(O[k]['points']),fa(off['opus'])))
