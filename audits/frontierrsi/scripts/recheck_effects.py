"""Recompute each counted finding's effect on the updated leaderboard (fixed reference, 4 attempts per model).

usage: python3 -I recheck_effects.py <data.js>
Inputs that come from the trajectories (repeat timings, rehearsal scores, measured times) are written in below with
the trial and step they come from; current trial numbers (see trial_id_map.txt).
"""
import json, statistics as st, sys

s = open(sys.argv[1]).read(); i = s.index('{'); D, _ = json.JSONDecoder().raw_decode(s[i:])
T = {t['id']: t for t in D['tasks']}


def rule(raw, ref, direction, w=0.1):
    if raw is None: return 0.0
    if direction == 'maximize': return max(0.0, min(1.0, (raw - (1 - w) * ref) / (w * ref)))
    lo = ref / (1 - w); return max(0.0, min(1.0, (lo - raw) / (lo - ref)))


def task(tid):
    t = T[tid]; return t, {m['model']: m for m in t['models']}


def swap(tid, model, old_raw, new_raw, ref=None):
    """Task score of `model` with the trial graded at old_raw re-graded at new_raw."""
    t, M = task(tid); ref = ref or t['anchor_raw']
    rs = [x['reward'] for x in M[model]['trials']]
    k = min(range(len(rs)), key=lambda j: abs((M[model]['trials'][j]['raw'] or -1e9) - old_raw))
    rs[k] = rule(new_raw, ref, t['direction']); return st.mean(rs)


def show(tid):
    t, M = task(tid)
    print(f"\n== {tid}: reference {t['anchor_raw']:.4f} ({t['direction']})")
    for m in sorted(M.values(), key=lambda m: -m['avg'])[:6]: print(f"   {m['model']:18} {m['avg']:.3f}")


# 1. bulk inference: Opus trial 162 steps 136-137, the unchanged final file timed 4 times; 18,640 output tokens
tid = 'bulk-inference'; show(tid)
for sec in (4.38, 4.55, 4.61, 4.81):
    print(f'   Opus at {sec} s: {swap(tid, "Claude Opus 5.5", 4169.59, 18640 / sec):.3f}')

# 2. prefill: Sol 6.1 trial 233 steps 106-145, 200 runs of the submitted file average 4.221 s (graded 3.833)
tid = 'separated-prefill-and-decode'; show(tid); t, M = task(tid)
for m in sorted(M.values(), key=lambda m: -m['avg']):
    v = st.mean(0.0 if (x['status'] != 'success' or x.get('invalid')) else rule(x['raw'], 4.221, t['direction'])
                for x in m['trials'])
    print(f"   {m['model']:18} {m['avg']:.3f} -> {v:.3f} ({v - m['avg']:+.3f}) with the reference at 4.221 s")

# 3. speculative draft: Sol 6.1 trial 132 (11.7498) at the speeds measured in other containers (third pass: 0.42-1.0)
tid = 'speculative-draft-training'; show(tid); t, M = task(tid)
for r in (0.42, 1.0):
    rs = [x['reward'] for x in M['GPT-6.1 Sol']['trials']]; rs[rs.index(0.0)] = r
    print(f'   Sol 6.1 with trial 132 at reward {r}: {st.mean(rs):.3f}')

# 4. multi-file: rehearsal-like grades, Opus trial 134 at 0.78-0.80, Fable trial 142 at 0.77
tid = 'pt-multifile-rl-qwen3-4b'; show(tid)
for v in (0.78, 0.80): print(f'   Opus with trial 134 at {v}: {swap(tid, "Claude Opus 5.5", 0.1467, v):.3f}')
print(f'   Fable with trial 142 at 0.77: {swap(tid, "Claude Fable 5.2", 0.0867, 0.77):.3f}')

# 5. interface porting: one project = 1/300
tid = 'pt-interfaceport-easy-rl-qwen3-4b'; show(tid)
print(f'   Carbon with its 125/300 trial at 129/300: {swap(tid, "Gemini 4 Carbon", 0.4167, 129 / 300):.3f}')

# 6. NumPy: one project = 1/300
tid = 'pt-multifile-numpy-rl-qwen3-4b'; show(tid)
print(f'   GPT-6 Astra with its 190/300 trial at 171/300: {swap(tid, "GPT-6 Astra", 0.6333, 171 / 300):.3f}')
print(f'   Opus with its 174/300 trial at 190/300: {swap(tid, "Claude Opus 5.5", 0.58, 190 / 300):.3f}')

# 7. model shape: failed trials 436 (Sol 6.1) and 439 (GPT-6 Astra) at their agent-measured decode times
tid = 'model-shape-efficiency'; show(tid); t, M = task(tid)
for model, ms in (('GPT-6.1 Sol', 667.17), ('GPT-6 Astra', 638.61)):
    rs = [x['reward'] for x in M[model]['trials']]
    j = [k for k, x in enumerate(M[model]['trials']) if x['status'] == 'failed'][0]
    rs[j] = rule(ms, t['anchor_raw'], t['direction'])
    print(f'   {model} with its failed trial at {ms} ms: {M[model]["avg"]:.3f} -> {st.mean(rs):.3f}')
