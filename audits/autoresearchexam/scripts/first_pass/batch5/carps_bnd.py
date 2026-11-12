import numpy as np, json, sys, os
root=sys.argv[1]
for split in ['intermediate','final']:
    man=json.load(open(os.path.join(root,split,'manifest.json')))
    for e in man['instances']:
        P=np.load(os.path.join(root,split,e['file']))
        one=(P==1.0).any(1).sum(); zero=(P==0.0).any(1).sum()
        print(split,e['file'],e['n'],e['k'],'pts_with_1.0:',one,'with_0.0:',zero)
