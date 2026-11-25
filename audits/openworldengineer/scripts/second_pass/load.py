import json,re
OWE='<OWE>'
def data():
    s=open(OWE+'/site/data.js').read()
    i=s.index('window.RWE_DATA = ')+len('window.RWE_DATA = ')
    j=s.rindex('}')+1
    return json.JSONDecoder().raw_decode(s[i:])[0]
def index():
    return json.load(open(OWE+'/site/index.json'))
