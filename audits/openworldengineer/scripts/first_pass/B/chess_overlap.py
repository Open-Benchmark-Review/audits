import gzip,json,sys,collections
T='<OWE>/repo/tasks/chess-puzzle-post-training'
def load(p): return [json.loads(l) for l in gzip.open(p,'rt') if l.strip()]
tr=load(T+'/environment/workspace/puzzles/train.jsonl.gz'); dv=load(T+'/environment/workspace/puzzles/dev/dev.jsonl.gz'); te=load(T+'/tests/data/test.jsonl.gz')
print(len(tr),len(dv),len(te)); print('keys train',sorted(tr[0].keys())); print('keys test',sorted(te[0].keys()))
print('sample test', json.dumps(te[0])[:800])
def fld(r,*ks):
    for k in ks:
        if k in r: return r[k]
    for v in r.values():
        if isinstance(v,dict):
            for k in ks:
                if k in v: return v[k]
    return None
for name,ks in [('id',('puzzle_id','PuzzleId','id','lichess_id')),('fen',('fen','FEN')),('url',('game_url','GameUrl','url'))]:
    a=set(map(str,filter(None,(fld(r,*ks) for r in tr+dv)))); b=[str(fld(r,*ks)) for r in te if fld(r,*ks)]
    print(name,'train+dev',len(a),'test',len(b),'overlap',len(set(b)&a))
# board-only fen overlap
bf=lambda f: ' '.join(str(f).split()[:4]) if f else None
a=set(bf(fld(r,'fen','FEN')) for r in tr+dv); b=[bf(fld(r,'fen','FEN')) for r in te]
print('board+side+castle+ep overlap',len(set(b)&a))
# game id overlap
g=lambda u: str(u).split('/')[-1].split('#')[0][:8] if u else None
a=set(g(fld(r,'game_url','GameUrl','url')) for r in tr+dv); b=[g(fld(r,'game_url','GameUrl','url')) for r in te]
print('game id overlap',len(set(b)&a)-(1 if None in a and None in b else 0))
for k in ['rating','Rating','tier','themes','Themes']:
    v=[fld(r,k) for r in te]; 
    if any(x is not None for x in v): print(k, collections.Counter(map(str,v)).most_common(5) if k in ('tier','themes','Themes') else (min(v),max(v)))
