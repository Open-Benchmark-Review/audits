import gzip,json,sys,glob,re
OWE='<OWE>'
task=sys.argv[1]; models=sys.argv[2].split(','); kws=sys.argv[3].split('|')
for m in models:
  for f in sorted(glob.glob(f'{OWE}/traj/{task}/{m}-a*.json.gz')):
    d=json.load(gzip.open(f)); blob=json.dumps(d['steps']).lower()
    print(m,d['attempt'],d['reward'],{k:len(re.findall(k,blob)) for k in kws})
