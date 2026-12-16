"""List steps whose command text (t) mentions benchmark datasets. Usage: python3 -I contam_benchsteps.py TRACE [ctx]"""
import json, sys, re
BENCH = re.compile(r"(hellaswag|winogrande|piqa|social_?i_?qa|commonsense_?qa|lambada|drop-gen2mc|squad|coqa|mmlu|ai2_arc|arc_easy|arc_challenge|arc-easy|arc-challenge|openbookqa|sciq|natural_questions|nq_open|nq-gen2mc|jeopardy|gsm8k|gsm_symbolic|gsm-symbolic|mbpp|humaneval|human_eval|multipl|evalplus|basic_skills|triviaqa|cruxeval|boolq|gen2mc|lighteval|benchmark)", re.I)
d = json.load(open(sys.argv[1])); ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 120
for i, s in enumerate(d['steps']):
    if s['k'] == 'say': continue
    t = str(s.get('t') or '')
    ms = list(BENCH.finditer(t))
    if not ms: continue
    kws = sorted(set(m.group(0).lower() for m in ms))
    m = ms[0]; a = max(0, m.start() - ctx); b = min(len(t), m.end() + ctx)
    print(f"[{i}] h={s['h']} {s['k']} kws={kws} len={len(t)} :: {t[a:b]!r}")
