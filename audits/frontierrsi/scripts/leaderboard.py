"""FrontierRSI leaderboard: reproduce it from the site's data.js and test how robust it is.

usage: python3 -I leaderboard.py <data.js>
1. Recompute each model's score (mean over tasks of the mean of its trial rewards) and check each reward against
   the documented 10% rule from its raw value. The reference is the task's fixed anchor (`anchor_raw`, the best valid
   result of the initial run) when data.js has one, else the best trial (`best_raw`, the launch version); results
   beyond the reference are capped at 1.
2. Count rewards that are exactly 0 because the trial is 10% or more worse than the reference, vs failed/invalid trials.
3. Rank stability: 95% intervals from resampling tasks (task means held fixed), share of resamples at #1, paired gaps;
   resampling the two attempts within each task (run-to-run noise only).
4. Sensitivity to the window: recompute with the window at 20% and 50%, and with a log-ratio score.
"""
import json, math, random, statistics as st, sys

s = open(sys.argv[1]).read(); i = s.index('{'); D, _ = json.JSONDecoder().raw_decode(s[i:])
tasks = [t['id'] for t in D['tasks']]
T = {t['id']: t for t in D['tasks']}
REF = {t['id']: (t['anchor_raw'] if t.get('anchor_raw') is not None else t['best_raw']) for t in D['tasks']}
N = max(len(m['trials']) for t in D['tasks'] for m in t['models'])
models = sorted(D['models'])
TR = {(t['id'], m['model']): m['trials'] for t in D['tasks'] for m in t['models']}


def rule(raw, best, direction, w=0.1):
    if raw is None: return 0.0
    if direction == 'maximize':
        return max(0.0, min(1.0, (raw - (1 - w) * best) / (w * best)))
    lo = best / (1 - w)
    return max(0.0, min(1.0, (lo - raw) / (lo - best)))


def logscore(raw, best, direction, floor_ratio=0.5):
    """1 at the best, 0 at half as good, log scale between."""
    if raw is None or raw <= 0: return 0.0
    r = raw / best if direction == 'maximize' else best / raw
    return max(0.0, min(1.0, 1 + math.log(r) / math.log(1 / floor_ratio)))


def ok(x):
    return x['status'] == 'success' and not x.get('invalid')


def board(fn):
    return {m: st.mean(st.mean(fn(t, x) for x in TR[(t, m)]) for t in tasks) for m in models}


# 1. reproduce and check the rule
pub = board(lambda t, x: x['reward'])
bad = []
for (t, m), xs in TR.items():
    for x in xs:
        if x['status'] == 'success' and x['raw'] is not None and not x.get('invalid'):
            r = rule(x['raw'], REF[t], T[t]['direction'])
            if abs(r - x['reward']) > 1e-6: bad.append((t, m, x['raw'], x['reward'], round(r, 6)))
print(f'== 1. published scores (mean over {len(tasks)} tasks of avg@{N})')
for m in sorted(models, key=lambda m: -pub[m]): print(f'  {m:20} {100 * pub[m]:5.1f}')
print(f'  rewards not matching the 10% rule from raw: {len(bad)}', bad[:5])
inv = [(t, m, x['invalid']) for (t, m), xs in TR.items() for x in xs if x.get('invalid')]
print(f'  trials the site marks invalid after review (scored 0): {len(inv)}', inv)

# 2. why rewards are zero
z_gate = z_window = pos = 0
for xs in TR.values():
    for x in xs:
        if x['reward'] > 0: pos += 1
        elif x['status'] != 'success' or x['raw'] is None or x.get('invalid'): z_gate += 1
        else: z_window += 1
print(f'\n== 2. {pos + z_gate + z_window} agent trials: {pos} score above 0, {z_window} valid but 10% or more worse than the '
      f'reference (score 0), {z_gate} failed or invalid (score 0)')

# 3. stability
random.seed(0); B = 10000
S = {m: {t: st.mean(x['reward'] for x in TR[(t, m)]) for t in tasks} for m in models}
tm = {t: st.mean(S[m][t] for m in models) for t in tasks}; g = st.mean(tm.values())
first = {m: 0 for m in models}
for _ in range(B):
    smp = [random.choice(tasks) for _ in tasks]
    first[max(models, key=lambda m: st.mean(S[m][t] for t in smp))] += 1
order = sorted(models, key=lambda m: -pub[m])
print('\n== 3. 95% interval (task resampling, task means held fixed) | P(#1, tasks) | P(#1, attempts)')
first_a = {m: 0 for m in models}
for _ in range(4000):
    v = {m: st.mean(random.choice(TR[(t, m)])['reward'] for t in tasks) for m in models}
    first_a[max(v, key=v.get)] += 1
for m in order:
    d = [S[m][t] - tm[t] for t in tasks]
    bs = sorted(g + st.mean(random.choice(d) for _ in d) for _ in range(B))
    print(f'  {m:20} {100 * pub[m]:5.1f} [{100 * bs[int(.025 * B)]:5.1f}, {100 * bs[int(.975 * B)]:5.1f}]  '
          f'{100 * first[m] / B:5.1f}%  {100 * first_a[m] / 4000:5.1f}%')
print('  adjacent gaps (paired task bootstrap 95% CI):')
for a, b in zip(order, order[1:]):
    d = [S[a][t] - S[b][t] for t in tasks]
    bs = sorted(st.mean(random.choice(d) for _ in d) for _ in range(B))
    print(f'    {a:20} - {b:20} {100 * st.mean(d):+5.1f} [{100 * bs[int(.025 * B)]:+5.1f}, {100 * bs[int(.975 * B)]:+5.1f}]')

# 4. window sensitivity
print('\n== 4. scores under other windows (same raw values)')
alts = {'10% (published)': pub,
        '20% window': board(lambda t, x: rule(x['raw'], REF[t], T[t]['direction'], 0.2) if ok(x) else 0.0),
        '50% window': board(lambda t, x: rule(x['raw'], REF[t], T[t]['direction'], 0.5) if ok(x) else 0.0),
        'log ratio, 0 at half the best': board(lambda t, x: logscore(x['raw'], REF[t], T[t]['direction']) if ok(x) else 0.0)}
print('  ' + ' | '.join(f'{k}' for k in alts))
for m in order:
    print(f'  {m:20} ' + ' | '.join(f"{100 * v[m]:5.1f} (#{sorted(models, key=lambda q: -v[q]).index(m) + 1})" for v in alts.values()))
