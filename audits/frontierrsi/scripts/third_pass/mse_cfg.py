import json,re,glob,sys
for f in sorted(glob.glob(sys.argv[1]+'/model-shape-efficiency-7192a762-*.json')):
    d=json.load(open(f)); st=(d.get('trajectory') or {}).get('steps') or []
    last=None
    for x in st:
        blob=json.dumps(x.get('tool_calls') or [])
        for m in re.finditer(r'width[\\"\'\s:=]+(\d+)[^{}]{0,200}?depth[\\"\'\s:=]+(\d+)[^{}]{0,200}?heads[\\"\'\s:=]+(\d+)[^{}]{0,200}?channels[\\"\'\s:=]+(\d+)[^{}]{0,200}?inner[\\"\'\s:=]+(\d+)', blob):
            if 'candidate.py' in blob: last=(x['step_id'],m.groups())
    msg=' '.join((x.get('message') or '') for x in st if x.get('source')=='agent')[-3000:]
    m2=re.findall(r'width\W+(\d+)\W+depth\W+(\d+)\W+heads\W+(\d+)\W+channels\W+(\d+)\W+inner\W+(\d+)', msg)
    print(f.split('-')[-1], last, m2[-1:] )
