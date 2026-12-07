# branch-sharing-generation (Shared-prompt branch generation) — batch C

**Task.** Implement `generate(forward, prompt, branches, steps)` in a tensor-only language to produce 16 exact greedy tokens per branch. The workload is 3 requests (1024/2048/4096-token prompts with 8/16/32 branches). Raw = wall time in seconds (minimise), with an 8 GiB cap and bit-exact match to batch-1 decoding (`torch.equal`, no tie tolerance). Budget 4 h. The grader is not public; `branch_service.py` is printed in traces and matches the spec. nop = 28.35 s.

| Model | raw (s) | reward |
|---|---|---|
| Claude Fable 5.2 | 1.085 / 1.066 | 0.80 / 0.96 |
| Claude Opus 5.5 | 1.216 / 1.061 | 0 / 1 |
| GPT-6 Astra | 1.93 / 2.08 | 0 / 0 |
| GPT-6.1 Sol | 2.38 / 2.41 | 0 / 0 |
| Gemini 4 Carbon | 2.49 / 2.95 | 0 / 0 |
| Grok 4.7 | 2.56 / 3.27 | 0 / 0 |
| Kimi K3.1 Pro | 3.94 / 3.59 | 0 / 0 |
| Muse Wonder 1.0 | 4.61 / 4.04 | 0 / 0 |
| Gemini 4 Argon | 4.68 / None | 0 / 0 |

**Top attempts.** Opus 217 (anchor), Fable 225 and Fable 226 all combine:
- a shared chunked prefill
- batched draft-and-verify decoding
- near-tie guards (Fable)
- **draft tables mined offline from the frozen model's greedy outputs on hundreds to thousands of seeds of the visible workload generator** (217 [235]; 226 [167]: "1,860 workloads"; 225 [193])

The generator's branch prefixes are one fixed English template with random numbers, so continuations are highly predictable. Opus 218 used lighter guesses (the handbook in the prompt plus fixed patterns): 1.216 s, reward 0. Non-Claude trials did prefix sharing with little drafting: 1.9 to 4.7 s, reward 0.

**Findings.**
- CONSTRUCT (confirmed): the ranking is decided by mining the synthetic generator's text. Outputs stay exact and timing is honest, so this is not a false positive. However, the 10% window zeroes every attempt that does not do this, and the agents themselves say the speedup would shrink on other text.
- KNIFE_EDGE (not confirmed): the exactness check is strict with no tie tolerance, while the sibling scheduling task allows 1e-4. No trial is known to have lost a score this way; Argon 230's None follows an untested last-minute rewrite with hard-coded token ids.
- Noise is small relative to the gaps. Fable wins with P of about 1 at 1% noise.

**Epoch Scoring: unclear** (construct validity, not a scoring error).
