import sys,numpy as np
def varint(b,i):
    r=0;s=0
    while True:
        c=b[i];i+=1;r|=(c&0x7f)<<s;s+=7
        if c<0x80: return r,i
def pieces(path):
    b=open(path,'rb').read();i=0;out=[]
    while i<len(b):
        key,i=varint(b,i);f=key>>3;wt=key&7
        if wt==2:
            l,i=varint(b,i);sub=b[i:i+l];i+=l
            if f==1:
                j=0;p=None
                while j<len(sub):
                    k,j=varint(sub,j);ff=k>>3;w=k&7
                    if w==2:
                        ll,j=varint(sub,j);
                        if ff==1:p=sub[j:j+ll].decode('utf-8','replace')
                        j+=ll
                    elif w==0: _,j=varint(sub,j)
                    elif w==5: j+=4
                    elif w==1: j+=8
                out.append(p)
        elif wt==0: _,i=varint(b,i)
        elif wt==5: i+=4
        elif wt==1: i+=8
    return out
P=pieces(sys.argv[1])
def dec(ids):
    s=''
    for t in ids:
        p=P[t]
        if p.startswith('<0x') and p.endswith('>'): s+=chr(int(p[3:-1],16))
        else: s+=p.replace('▁',' ')
    return s
for ph in sys.argv[3:]:
    z=np.load(sys.argv[2]+'/'+ph+'/features.npz',allow_pickle=False); t=np.load(sys.argv[2]+'/'+ph+'/truth.npz',allow_pickle=False)
    seen=set()
    for i in range(len(t['behaviour_row'])):
        r=int(t['behaviour_row'][i])
        if r in seen: continue
        seen.add(r)
        pre=dec(z['prefix_ids'][i][:z['prefix_len'][i]]); tg=dec(z['target_ids'][i][:z['target_len'][i]])
        print(ph,r,'| GOAL:',pre[-160:].replace('\n',' '),'| TARGET:',tg)
