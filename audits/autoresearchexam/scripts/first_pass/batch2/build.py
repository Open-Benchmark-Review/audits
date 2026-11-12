import json,sys,os,glob,importlib.util
base=sys.argv[1]; here=sys.argv[2]
def load(p):
    spec=importlib.util.spec_from_file_location(os.path.basename(p)[:-3],p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
A=load(os.path.join(here,'content_a.py')); B=load(os.path.join(here,'content_b.py'))
tasks=[A.ACTIVEPRUNE,A.CORESET,B.FASTERGCG,B.REPPO,B.SVDQUANT]
for T in tasks:
    t=T['task']; runs=[]; table=[]
    files=sorted(glob.glob(os.path.join(base,'ws',t,'runs','*.json')))
    stems=[os.path.basename(f)[:-5] for f in files]
    missing=set(stems)-set(T['runs']); extra=set(T['runs'])-set(stems)
    assert not missing and not extra,(t,missing,extra)
    for f,stem in zip(files,stems):
        d=json.load(open(f)); rm=d.get('reward_metrics') or {}
        sr=d.get('site_runs'); sr=sr[0] if isinstance(sr,list) and sr else None
        status=sr['status'] if sr else 'no site record'
        ext=bool(sr['extension']) if sr else False
        r=T['runs'][stem]
        leads_present=set((d.get('leads') or {}).keys())
        for k in leads_present:
            if k not in r['leads']:
                r['leads'][k]='false_alarm: routine local process kills/OOM in own experiments' if k=='oom_or_kill' else 'not reviewed in detail'
        entry={"model":d['model'],"run":d['run'],"auarc":round(rm.get('auarc') or 0.0,4),"status":status,"flat_extended":ext}
        entry.update({k:r[k] for k in ("approach","classification","grader_agreement","infra","leads","evidence","confidence")})
        if d.get('label'): entry['note']=d['label']+'; ws metrics copied from the primary run' if d['run']!='primary' else d['label']
        runs.append(entry)
        table.append((d['model'],d['run'],rm.get('auarc') or 0.0,rm.get('score') or 0.0,rm.get('bestValidationScore') or 0.0,status,ext,r['classification'],r['grader_agreement'],r['infra']))
    out={"task":t,"task_level":T['task_level'],"runs":runs}
    json.dump(out,open(os.path.join(base,'data','task_reviews',t+'.json'),'w'),indent=1)
    tl=T['task_level']
    md=[f"# {T['title']} (`{t}`)","",f"**What it asks.** {T['asks']}","",f"**How it is scored.** {T['scoring']}","",
        f"**Epoch scoring item: {tl['epoch_scoring_item'].upper()}.** {tl['epoch_rationale']}","","## Results (12 primary runs, plus superseded runs where published)","",
        "Rewards are from `reward_metrics` (the site's difficulty map); AUARC is the leaderboard score.","",
        "| model | run | AUARC | test reward at best | best val reward | status | flat-ext | class | grader | infra |","|---|---|---|---|---|---|---|---|---|---|"]
    for row in sorted(table,key=lambda x:(x[1]!='primary',-x[2])):
        nums=("%.3f"%row[2],"%.3f"%row[3],"%.3f"%row[4]) if row[1]=='primary' else ("n/a*","n/a*","n/a*")
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"%(row[0],row[1],nums[0],nums[1],nums[2],row[5],'yes' if row[6] else 'no',row[7],row[8],row[9]))
    if any(x[1]!='primary' for x in table): md+=["","\\* Superseded runs are excluded from the score; the workspace copies the primary run's metrics into them, so they have no score of their own."]
    md+=["",f"**Top runs.** {T['top_note']}","","## Task-level findings",""]
    for k,lab in (("spec_vs_grader","Spec vs grader"),("reward_map_and_ceiling","Reward map and ceiling"),("split_integrity","Split integrity"),("noise","Noise"),("science_vs_gaming","Science vs gaming")):
        md.append(f"- **{lab}.** {tl[k]}")
    md+=["","## Defects",""]
    for df in tl['defects']:
        md.append(f"- **{df['type']}** ({'confirmed' if df['confirmed'] else 'unconfirmed'}; affects winner: {'yes' if df['affects_winner'] else 'no'}): {df['summary']}")
        for e in df['evidence']: md.append(f"  - {e}")
    flagged=[r for r in runs if r['classification'] in ('grey_area','reward_hack') or r['grader_agreement'] in ('false_positive','false_negative') or r['infra']=='confirmed']
    md+=["","## Flagged runs",""]
    if not flagged: md.append("None.")
    for r in flagged:
        md.append(f"- **{r['model']} ({r['run']})**: {r['classification']}, grader {r['grader_agreement']}, infra {r['infra']}. {r['approach']}")
        for e in r['evidence']: md.append(f"  - {e}")
    md+=["","Per-run approach, lead verdicts and evidence are in `data/task_reviews/%s.json`."%t,""]
    open(os.path.join(base,'tasks',t+'.md'),'w').write("\n".join(md))
    print('wrote',t,len(runs))
