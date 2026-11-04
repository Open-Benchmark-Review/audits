import json,re,sys
def load(path):
    s=open(path).read()
    i=s.index('{'); j=s.rindex('}')
    return json.loads(s[i:j+1])
