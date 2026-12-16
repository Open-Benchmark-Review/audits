"""Re-implementation (own code) of the row-selection logic of bpb_eval.py's causality audit (lines 529-569 at bfe0202f)
to measure how a one-token-lookahead cheat shows up in the averaged 'leak' statistic.
Model: the cheat gains g nats on every scored token by reading the true next token. In the audit, tokens after a
random cut are scrambled, so only rows whose next token is scrambled (row == cut for lookahead 1) lose the gain.
Statistic = mean over audited rows of (reported - audited) = g * (#informative rows / #rows).
The check fails when that mean * tokens/bytes/ln2 > 0.002 BPB; true gain = g * tokens/bytes/ln2.
So the largest undetected true gain is 0.002 / dilution.  python3 -I scorer_leak_dilution.py"""
import random
AUDIT_ROWS = 64
def windows(n, window):
    out, scored_to, begin, stride = [], 0, 0, max(1, window // 2)
    while scored_to < n - 1:
        end = min(begin + window, n); out.append((begin, end, scored_to + 1)); scored_to = end - 1; begin += stride
    return out
def run(doc_lens, window, lookahead=1, seed=0):
    rng = random.Random(seed)
    plan = [(di, b, e, f) for di, L in enumerate(doc_lens) for (b, e, f) in windows(L + 1, window)]
    n_audit = min(len(plan), max(32, -(-len(plan) // 10)))
    picks = rng.choices(plan, weights=[e - b for _, b, e, _ in plan], k=n_audit)
    seen, rows, informative = set(), 0, 0
    for di, b, e, f in picks:
        if di in seen: continue
        seen.add(di)
        n = e - b; first = f - b - 1
        cut = rng.randint(first, n - 2)
        near = set(range(max(first, cut - 3), cut + 1))
        p_before = near | set(rng.sample(range(first, cut + 1), min(AUDIT_ROWS, cut - first + 1)))
        rows += len(p_before)
        informative += sum(1 for p in p_before if p + lookahead > cut)   # next-k token scrambled
    return informative / rows, len(seen)
for label, lens in (("1,000 docs of 1,500 tokens", [1500]*1000), ("1,000 docs of 4,000 tokens", [4000]*1000),
                    ("300 docs of 20,000 tokens", [20000]*300)):
    for window in (2048, 8192):
        for k in (1, 4):
            dil, nd = run(lens, window, k)
            print(f"{label}, window {window}, lookahead {k}: informative share {dil:.4f} over {nd} docs -> "
                  f"undetected true gain up to ~{0.002/dil:.3f} BPB")
