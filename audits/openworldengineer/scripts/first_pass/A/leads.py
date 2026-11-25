import json, sys, os, glob
OWE, task = sys.argv[1], sys.argv[2]
types = sys.argv[3].split(',') if len(sys.argv) > 3 else ['grader_paths','net_attempt','timing_patch','web_self','intent']
for f in sorted(glob.glob(f'{OWE}/screen/leads/{task}__*.json')):
    d = json.load(open(f))
    for t in types:
        for item in d['leads'].get(t, []):
            print(f"{d['model']}-a{d['attempt']:02d} {t} [{item[0]}] " + ' | '.join(str(x)[:260].replace('\n',' ') for x in item[1:]))
