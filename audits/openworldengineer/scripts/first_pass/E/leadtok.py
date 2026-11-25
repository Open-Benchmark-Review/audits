import json, sys, re, collections
d = json.load(open(sys.argv[1])); typ = sys.argv[2]
rx = re.compile(r'/tests\b[\w/.-]*|grade\.py|d2cgrade\w*|s2cgrade\w*|reward\.json|reward\.txt|hidden[\w/.-]*|/logs/verifier', re.I)
c = collections.Counter()
for step, a, o in d['leads'].get(typ, []):
    for m in rx.findall(a): c[m] += 1
print(c.most_common(15))
