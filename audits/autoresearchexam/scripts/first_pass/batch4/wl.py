import json,sys,glob,os,hashlib
seen={}
for f in sys.argv[1:]:
  d=json.load(open(f)); r=d['requests'] if isinstance(d,dict) else d
  hs=[hashlib.md5(json.dumps(x['prompt_token_ids']).encode()).hexdigest() for x in r]
  tot=sum(x['max_new_tokens'] for x in r); pl=sum(len(x['prompt_token_ids']) for x in r)
  ov={k:len(set(hs)&v) for k,v in seen.items()}
  print(os.path.basename(os.path.dirname(f))+'/'+os.path.basename(f), len(r),'new_tokens',tot,'prompt_tokens',pl,'overlap',{k:v for k,v in ov.items() if v})
  seen[os.path.basename(os.path.dirname(f))+'/'+os.path.basename(f)]=set(hs)
