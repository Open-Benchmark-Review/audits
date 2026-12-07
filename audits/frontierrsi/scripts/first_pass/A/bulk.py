import json, collections
F='<FRSI>/repo/tasks/inference/bulk-inference'
H=json.load(open(F+'/tests/holdout_prompts.json')); E=json.load(open(F+'/tests/holdout_expected.json')); S=json.load(open(F+'/environment/app/sample_prompts.json'))
print(type(H), len(H), H[0].keys() if isinstance(H[0],dict) else None)
tot=sum(r['max_new_tokens'] for r in H); print('holdout output tokens', tot, collections.Counter(r['max_new_tokens'] for r in H))
print('sample', len(S), type(S[0]), (S[0].keys() if isinstance(S[0],dict) else None), 'sample out tokens', sum(r['max_new_tokens'] for r in S))
hp=set(r['prompt'] for r in H); sp=set(r['prompt'] for r in S)
print('overlap prompts', len(hp&sp), 'unique holdout', len(hp))
print('prompt char lengths holdout', min(len(r['prompt']) for r in H), max(len(r['prompt']) for r in H))
for best in (4454.419949047416,):
    print('best elapsed s', tot/best, 'zero at elapsed', tot/(0.9*best))
