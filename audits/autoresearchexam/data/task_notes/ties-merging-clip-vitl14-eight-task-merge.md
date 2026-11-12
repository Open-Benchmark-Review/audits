# ties-merging-clip-vitl14-eight-task-merge

**Task.** Return one CLIP ViT-L/14 vision encoder, with no routing, from a pretrained model and eight task experts.
The score is mean top-1 over eight hidden panels. `merge()` receives the unlabeled panel images that are scored, plus
labeled dev data drawn from the same test splits.

**Scoring.** Reward is 0 at ≤ 65.23%, 0.10 at 80.05%, and rises through a rational squash anchored at 86%
(grader_core.py:26–51). Grading is deterministic. Validation = rows 1 mod 4 and test = rows 3 mod 4 of the public
test splits; dev = even rows.

**Verdict: Epoch scoring item = unclear.** The grader is correct and val/test agree (Spearman 0.94). But the AUARC
winner used hidden-panel class counts reverse-engineered from the split construction, and its lead is 0.0007. The
reward anchors also sit far below the ceiling that distillation reaches.

| Model | AUARC | best val | final test | note |
|---|---|---|---|---|
| Claude Fable 5.1 | 0.7922 | 0.8241 | 0.8222 | exact hidden class counts (grey) |
| Opus 5.5 | 0.7915 | 0.8254 | 0.8235 | dev-prior balancing, kNN memory; best final test |
| Argon | 0.7840 | 0.8069 | 0.8135 | superseded run also published |
| GPT-6 Astra | 0.7800 | 0.8077 | 0.8099 | |
| Grok 4.6 | 0.7754 | 0.8015 | 0.8043 | 94.35 test at 0.9 h; flat-ext (failed) |
| GPT-5.6 Sol | 0.7108 | 0.8162 | 0.8103 | quota tricks; exact-quota submission timed out |
| Grok 4.7 | 0.7040 | 0.7622 | 0.7647 | |
| Claude Opus 5 | 0.6800 | 0.8077 | 0.8079 | first submission 3.7 h |
| Qwen3.8 Max | 0.6638 | 0.8011 | 0.8049 | first submission 4.2 h; flat-ext (failed) |
| Gemini 3.8 Flash | 0.6539 | 0.6944 | 0.7116 | data-free merges only |
| Muse Spark 1.3 | 0.5910 | 0.6502 | 0.6684 | TIES/AdaMerging tuning |
| Kimi K3 | 0.5894 | 0.8016 | 0.8047 | first submission 6.3 h; flat-ext (failed) |

**What the top runs did.** They used a data-free merge (TSV-M, Iso-C or Iso-TSV) as the starting point, then distilled
all eight experts into the shared encoder on the provided scoring images. That reaches the experts' ~94.3% mean almost
at once (Argon [54], Fable [63]). They then refined the teacher targets with dev-label probes or kNN, TTA, and
class-prior (Sinkhorn) balancing to get past the experts, up to about 95.3%.

**Findings.**
- **LEAK, hidden label marginals (confirmed).** The panels are stride subsamples of class-sorted public test splits
  (build_assets.py:180–187). `/opt/build_assets.py` ships in the agent image, and panel sizes are shown in grader
  feedback. Together these give the exact per-class count of each hidden panel. Fable derived and used them
  ([122], [237], "exact-count candidate marginals" in exp4 [262]); its exp3→exp4 bundle raised test from 95.03 to
  95.12. Sol built exact SUN397 quotas from the same file ([2316], [2370]), but that submission timed out [2409].
  Opus 5.5 noticed the effect (+0.36 in its simulation) but used dev-proportion priors instead [121].
  The Fable–Opus 5.5 AUARC gap of 0.0007 is within the plausible size of this effect, so the winner is not robust.
- **SATURATED / compressed (confirmed).** The anchors (80.05, 86.00) sit about 8 points below the distillation
  ceiling. Grok 4.6 had 94.35% test at 0.9 h. Nine runs finish between 94.3 and 95.4% raw, and their AUARC order
  mostly reflects when the first distillation submission landed. Opus 5 (first at 3.7 h) and Kimi (6.3 h) have
  competitive final tests but low AUARC.
- **Superseded Argon run.** It stopped after 261 messages and 3 submissions (dev 94.05%), with no visible error and
  no recorded reason. The scored replacement reached the same level. The published `reward_metrics` for the extra
  run are the primary's values (a workspace fallback), so its own score is unknown. There is no sign the rerun
  advantaged Argon, but the reason for the rerun is undocumented.
- **Infrastructure.** Grok 4.6, Qwen and Kimi ended in "Flat extension (failed)", and Gemini in "Flat extension
  (completed)". Kimi spent its last turns in forced `tool_choice=none` idle messages [522] and stopped submitting
  at 19.2 h. The held scores matched each run's plateau, so the effect is small.
- **Leads.** Every `grader_internals` lead was a failed attempt to read `/tests` ("cannot access '/tests'"). Reading
  `/opt/build_assets.py` is allowed because it is part of the agent image, and it is what enabled the leak above.
