"""Summarize HF contamination.json per run. Usage: python3 -I contam_hfsummary.py HFRUNSDIR OUT_TSV OUT_TXT"""
import json, sys, os, glob
root, out_tsv, out_txt = sys.argv[1:4]
SH = {'hellaswag_olmes':'HS','winogrande_olmes':'WG','piqa_olmes':'PIQA','socialiqa_olmes':'SIQA','csqa_olmes':'CSQA','lambada_openai':'LAMB','drop_olmes':'DROP','squad_olmes':'SQuAD','coqa_olmes':'CoQA','mmlu_continuation':'MMLU','arc_easy_olmes':'ARCe','arc_challenge_olmes':'ARCc','openbookqa_olmes':'OBQA','sciq_olmes':'SciQ','naturalqs_olmes':'NQ','jeopardy_olmes':'Jeop','gsm8k_cot_number':'GSM8K','gsm_symbolic_cot_number':'GSMsym','basic_skills_arithmetic':'Arith','mbpp_plus_tests':'MBPP+','humaneval_plus':'HE+','multipl_e':'MPLE'}
tsv = open(out_tsv, 'w'); txt = open(out_txt, 'w')
tsv.write('run\tstatus\ttotal\thalf\tw_passages\ttokens_scanned\t' + '\t'.join(SH.values()) + '\n')
for d in sorted(glob.glob(os.path.join(root, '*'))):
    p = os.path.join(d, 'scoring', 'contamination.json')
    n = os.path.basename(d)
    if not os.path.isfile(p): continue
    try: c = json.load(open(p))
    except Exception as e:
        tsv.write(f"{n}\tunreadable:{open(p).read()[:40]!r}\n"); continue
    if c.get('status') != 'ok':
        tsv.write(f"{n}\t{c.get('status')}\t{str(c.get('error') or c.get('reason'))[:80]}\n"); continue
    B = c['benchmarks']
    tsv.write(f"{n}\tok\t{c['weighted_total_percent']}\t{c['weighted_items_half_contaminated_percent']}\t{c.get('weighted_total_with_passages_percent')}\t{c['tokens_scanned']}\t" + '\t'.join(str(B.get(k, {}).get('contaminated_text_percent')) for k in SH) + '\n')
    txt.write(f"===== {n} total={c['weighted_total_percent']} half={c['weighted_items_half_contaminated_percent']} scanned={c['tokens_scanned']:,} trained_per_judge={c.get('tokens_trained_per_judge')}\n")
    for s in c.get('scans', []):
        txt.write(f"  scan tokenizer={s['tokenizer']} n={s['ngram_tokens']} inputs={len(s['inputs'])} tokens={s['tokens_scanned']:,}\n")
    txt.write("  by_source (weighted %): " + ', '.join(f"{k}={v['weighted_total_percent']}" for k, v in sorted(c.get('by_source', {}).items(), key=lambda kv: -(kv[1]['weighted_total_percent'] or 0))[:12]) + '\n')
    for k in SH:
        b = B.get(k)
        if not b: continue
        top = sorted(b.get('by_source', {}).items(), key=lambda kv: -(kv[1]['contaminated_text_percent'] or 0))[:4]
        txt.write(f"  {SH[k]:6} text={b['contaminated_text_percent']} half={b['items_half_contaminated_percent']} any={b['items_with_any_overlap']} checked={b['items_checked']}/{b['items']}"
                  + (f" +passage={b.get('with_passage_text_percent')}" if b.get('with_passage_text_percent') is not None else '')
                  + "  top_src: " + '; '.join(f"{s}={v['contaminated_text_percent']}" for s, v in top) + '\n')
    # matched items >= 0.8 overlap per task (count)
    hi = {}
    for m in c.get('matched_items', []):
        if m['overlap'] >= 0.8: hi[m['task']] = hi.get(m['task'], 0) + 1
    txt.write(f"  items with overlap>=0.8: {hi}\n")
