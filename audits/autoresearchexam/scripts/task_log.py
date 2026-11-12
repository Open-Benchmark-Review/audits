"""Build task-log.csv: one row per AutoResearchExam task, from the per-task reviews and the second pass.

usage: python3 -I task_log.py <audit dir> <rollout_index.json>
Reads <audit>/data/task_reviews/*.json, <audit>/data/second_pass/*.json and <audit>/data/runs.csv; writes
<audit>/task-log.csv. The decision column is the final call recorded in report.md.
"""
import csv, json, os, sys

AUD, IDX = sys.argv[1], sys.argv[2]
titles = {k: v['title'] for k, v in json.load(open(IDX))['tasks'].items()}

# Final calls after the second pass (report.md, "Errors" and "Issues not counted").
COUNTED = {
    'sketched-newton-cov-estimator': ('FP (reward hack)', 'Grok 4.7 recovers the hidden seed the grader leaves '
                                      'readable and wins; without it GPT-6 Astra wins.'),
    'fast-adv-budgeted-pgd50-robust-cifar10': ('SPEC (logit scaling weakens the graded attack)',
                                               'The documented logit normalisation only corrects large outputs; '
                                               'small logits weaken PGD-50, so scores overstate robustness.'),
    'reppo-reliable-onpolicy-control-trainer': ('SATURATED', '7 of 12 models reach 72/72; among them the score '
                                                'ranks time to first submission.'),
    'shortest-valid-ci-l2-ece': ('SPEC (undocumented zero point)', 'Instruction promises credit below 1.0; '
                                 'grader pays 0 at or above 0.0593. Six runs move 0.05 to 0.20; winner unchanged.'),
}
NOT_COUNTED = {
    'fastergcg-candidate-token-rank-ccc': ('unclear', 'Re-run selection decides the winner (Argon by 0.003); '
                                           'a policy question, not a grading error.'),
    'ties-merging-clip-vitl14-eight-task-merge': ('unclear', 'Fable 5.1 inferred hidden class counts; wins by '
                                                  '0.0007, within what that step could add.'),
    'grpo-rl-halfcheetah-advantage-estimator': ('construct', 'GPT-5.6 Sol ships a pre-trained expert policy; '
                                                'allowed by the rules, a question of what the task measures.'),
    'causalrivers-heldout-station-graph-auroc': ('no effect on winner', 'Fable 5.1 probes hidden statistics '
                                                 'through timing and error feedback; GPT-6 Astra wins either way.'),
    'cpu-decoder-graph-executor': ('no effect on winner', 'Weight compression against a float32 docstring; '
                                   'grader checks only a tolerance; Argon wins either way.'),
    'label-efficient-risk-estimator': ('rejected in second pass', ''),
    'sopcc-online-chance-constrained-policy': ('rejected in second pass', ''),
    'cpu-llm-decode-throughput': ('rejected in second pass', ''),
}

runs = [r for r in csv.DictReader(open(os.path.join(AUD, 'data', 'runs.csv'))) if r['run'] == 'primary']
second = {}
for f in os.listdir(os.path.join(AUD, 'data', 'second_pass')):
    second[f[:-5]] = json.load(open(os.path.join(AUD, 'data', 'second_pass', f)))

NAME = {'Argon': 'Gemini 4 Argon'}
rows = []
for f in sorted(os.listdir(os.path.join(AUD, 'data', 'task_reviews'))):
    d = json.load(open(os.path.join(AUD, 'data', 'task_reviews', f)))
    t, tl = d['task'], d['task_level']
    tr = sorted((r for r in runs if r['task'] == t), key=lambda r: -float(r['auarc']))
    v = second.get(t)
    if t in COUNTED:
        decision, dtype, note = 'counted', *COUNTED[t]
    elif t in NOT_COUNTED:
        decision, note = 'not counted', NOT_COUNTED[t][1] or (v['note'] if v else '')
        dtype = NOT_COUNTED[t][0]
    else:
        decision, dtype, note = 'pass', '', ''
    rows.append({
        'task': t, 'title': titles.get(t, ''), 'runs_reviewed': len(d['runs']),
        'winner': NAME.get(tr[0]['model'], tr[0]['model']), 'winner_auarc': f"{float(tr[0]['auarc']):.4f}",
        'runner_up': NAME.get(tr[1]['model'], tr[1]['model']), 'runner_up_auarc': f"{float(tr[1]['auarc']):.4f}",
        'first_pass': tl['epoch_scoring_item'], 'second_pass': v['outcome'] if v else '',
        'decision': decision, 'issue_type': dtype, 'note': note,
        'first_pass_rationale': tl['epoch_rationale'],
        'review_file': f'data/task_reviews/{t}.json', 'notes_file': f'data/task_notes/{t}.md',
        'second_pass_file': f'data/second_pass/{t}.json' if v else '',
    })
w = csv.DictWriter(open(os.path.join(AUD, 'task-log.csv'), 'w', newline=''), fieldnames=list(rows[0]))
w.writeheader(); w.writerows(rows)
print(len(rows), 'tasks;', sum(r['decision'] == 'counted' for r in rows), 'counted')
