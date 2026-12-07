import json,sys
def load(p):
    s=open(p).read(); i=s.index('{'); 
    dec=json.JSONDecoder(); obj,_=dec.raw_decode(s[i:]); return obj
if __name__=='__main__':
    d=load(sys.argv[1])
    def walk(o,path,depth):
        if depth>4: return
        if isinstance(o,dict):
            for k,v in list(o.items())[:30]:
                print('  '*depth+str(k), type(v).__name__, (len(v) if hasattr(v,'__len__') else v))
                walk(v,path+[k],depth+1)
        elif isinstance(o,list) and o:
            walk(o[0],path+[0],depth+1)
    walk(d,[],0)
