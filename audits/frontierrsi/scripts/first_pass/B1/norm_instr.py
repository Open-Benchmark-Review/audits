import json,sys,re,hashlib
d=json.load(open(sys.argv[1])); st=d['trajectory']['steps']
m=[x for x in st if x.get('source')=='user'][0]['message']
m=m if isinstance(m,str) else json.dumps(m)
m=re.sub(r'</?USER_REQUEST>','',m); m=m.split('<ADDITIONAL_METADATA>')[0].strip()
if len(sys.argv)>2: print(m)
else: print(hashlib.md5(m.encode()).hexdigest(), len(m), d.get('task_version_id'))
