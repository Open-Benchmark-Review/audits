import sys,numpy as np
for p in sys.argv[1:]:
    z=np.load(p,allow_pickle=False)
    print(p.split('/')[-2:], {k:(z[k].shape,str(z[k].dtype)) for k in z.files})
