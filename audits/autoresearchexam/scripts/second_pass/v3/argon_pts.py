import json,re,sys
web=sys.argv[1]; slot=sys.argv[2]
site_s=open(web+'/site-data.js').read(); site,_=json.JSONDecoder().raw_decode(site_s[site_s.index('{'):])
names=[t['name'] for t in site['tasks']]; k=[i for i,n in enumerate(names) if slot in n][0]
s=open(web+'/argon-live-data.js').read(); m=re.search('const ARGON_LIVE=',s); d,_=json.JSONDecoder().raw_decode(s[m.end():])
print(slot,k,' '.join('%.2fh:%.4f'%(p['seconds']/3600,p['value']) for p in d['runs'][k]['points']))
