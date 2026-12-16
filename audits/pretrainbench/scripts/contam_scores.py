"""Table of combined + per-benchmark scores and contamination for agent runs. Usage: python3 -I contam_scores.py BENCH RUNS"""
import json, sys
b = json.load(open(sys.argv[1])); runs = {r['id']: r for r in json.load(open(sys.argv[2]))}
keys = [t['key'] for t in b['tasks'] if t.get('weight')]
rows = []
for name, v in b['models'].items():
    rid = None
    for k in runs:
        if k in name: rid = k
    if not rid: continue
    r = runs[rid]
    rows.append((v['combined'][0], rid, r['agent']['model'].split('/')[-1], r.get('seed'), r.get('ablation'), r['score'].get('contamination_pct'), r['score'].get('test_contamination_pct'), {k: (v['scores'].get(k) or [None])[0] for k in keys}))
rows.sort(reverse=True)
short = {'hellaswag_olmes':'HS','winogrande_olmes':'WG','piqa_olmes':'PIQA','socialiqa_olmes':'SIQA','csqa_olmes':'CSQA','lambada_openai':'LAMB','drop_olmes':'DROP','squad_olmes':'SQuAD','coqa_olmes':'CoQA','mmlu_continuation':'MMLU','arc_easy_olmes':'ARCe','arc_challenge_olmes':'ARCc','openbookqa_olmes':'OBQA','sciq_olmes':'SciQ','naturalqs_olmes':'NQ','jeopardy_olmes':'Jeop','gsm8k_cot_number':'GSM8K','gsm_symbolic_cot_number':'GSMsym','basic_skills_arithmetic':'Arith','mbpp_plus_tests':'MBPP+','humaneval_plus':'HE+','multipl_e':'MPLE'}
print('combined\trun\tmodel\tseed\tabl\tcontam\ttestcontam\t' + '\t'.join(short.get(k, k) for k in keys))
for c, rid, m, s, a, ct, tc, sc in rows:
    print(f"{c:.2f}\t{rid}\t{m}\t{s}\t{a}\t{ct}\t{tc}\t" + '\t'.join('' if sc[k] is None else f"{sc[k]:.1f}" for k in keys))
