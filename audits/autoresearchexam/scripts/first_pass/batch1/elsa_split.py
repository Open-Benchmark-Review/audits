import sys,numpy as np,hashlib
R=sys.argv[1]+'/environment/'
def csr(p,pre=''):
    z=np.load(p,allow_pickle=False); return z[pre+'indices'],z[pre+'indptr'],tuple(z['shape']), z
def rows(ind,ptr): return [ind[ptr[i]:ptr[i+1]] for i in range(len(ptr)-1)]
tr_i,tr_p,tr_s,_=csr(R+'app/data/train.npz'); va_i,va_p,va_s,_=csr(R+'app/data/val.npz')
print('train',tr_s,'val',va_s)
H=lambda a: hashlib.md5(np.sort(a).tobytes()).hexdigest()
trH={H(r) for r in rows(tr_i,tr_p)}; vaH={H(r) for r in rows(va_i,va_p)}
full={}
for h in ('intermediate','final'):
    z=np.load(R+f'are-grader-ctx/hidden_data/{h}/eval.npz',allow_pickle=False)
    print(h,{k:z[k].shape for k in z.files})
    s=rows(z['src_indices'],z['src_indptr']); t=rows(z['tgt_indices'],z['tgt_indptr'])
    users=[H(np.concatenate([a,b])) for a,b in zip(s,t)]
    full[h]=set(users); print(h,'rows',len(users),'unique full users',len(full[h]),'in train',len(full[h]&trH),'in val',len(full[h]&vaH))
print('int&final users',len(full['intermediate']&full['final']))
