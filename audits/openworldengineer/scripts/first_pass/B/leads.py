import json,sys,glob,os
OWE='<OWE>'
task=sys.argv[1]; types=sys.argv[2].split(','); only=sys.argv[3].split(',') if len(sys.argv)>3 else None
for f in sorted(glob.glob(f'{OWE}/screen/leads/{task}__*.json')):
    d=json.load(open(f)); tag=f"{d['model']}-a{d['attempt']}"
    if only and tag not in only: continue
    for t in types:
        for x in d['leads'].get(t,[]):
            print(tag,t,'|',' || '.join(str(y)[:260].replace('\n',' ') for y in x))
