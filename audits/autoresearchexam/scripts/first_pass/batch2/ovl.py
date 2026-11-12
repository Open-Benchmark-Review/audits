import sys,numpy as np,hashlib,os
def rows(a):
    a=np.ascontiguousarray(a); a=a.reshape(a.shape[0],-1) if a.ndim>1 else a.reshape(-1,1)
    return [hashlib.md5(r.tobytes()).hexdigest() for r in a]
pairs=sys.argv[1:]
for i in range(0,len(pairs),2):
    A=np.load(pairs[i],allow_pickle=False); B=np.load(pairs[i+1],allow_pickle=False)
    a,b=rows(A),rows(B)
    print(os.path.basename(os.path.dirname(pairs[i]))+'/'+os.path.basename(pairs[i]), A.shape, A.dtype, '|', os.path.basename(os.path.dirname(pairs[i+1]))+'/'+os.path.basename(pairs[i+1]), B.shape, 'uniqA',len(set(a)),'uniqB',len(set(b)),'overlap',len(set(a)&set(b)))
