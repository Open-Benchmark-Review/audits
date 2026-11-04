"""Re-implements inspect_ai MemoryDataset.shuffle_choices(seed) for GPQA Main (448 samples x 4 choices, correct answer
originally at index 0) and reports where the correct letter lands per final-eval seed, i.e. what a model that always
answers the same letter would score."""
import random, collections
for seed in (72332, 87681, 38992):
    rand = random.Random(seed); c = collections.Counter()
    for _ in range(448):
        pos = list(range(4)); rand.shuffle(pos)
        c["ABCD"[pos.index(0)]] += 1
    best = max(c.values())
    print(seed, dict(sorted(c.items())), f"best constant letter: {best/448:.3f}")
