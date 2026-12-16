# PreTrainBench trace review: Gemini 4 Neon (#2) and GPT-6.2 Astra (#3), plus Kimi K3.1 Pro seed 3 and Muse Wonder

Reviewer: OBR trace-review agent, 2026-12-14. **Every finding below is UNCONFIRMED** and needs a human to check it by hand.

## How to read the citations

- `(run id, step N, h=X)` is an index into `steps[]` of `ptb/site/data/traces/<run id>.json.dl`. Indices start at 0, and `h` is that step's `h` field. Judge files use their own step numbering, so they are cited by file path instead.
- Judge verdicts: `ptb/hf/runs/<name>/judge/judge.json`. GPU logs: `.../gpu/jobs.json`. Contamination scans: `.../scoring/contamination.json`. All are from HF revision 7ffb62ea.
- Helper scripts are in `scripts/`: `dump_trace.py`, `search_trace.py`, `steps_range.py` and `extract_instruction.py`.
- The rendered instruction texts I extracted are in `data/reviews/neon_astra62_extracts/`.
- Scorer splits come from `repo/evals/sandbox/olmes.py:30-52`: ARC-E/C **test**, HellaSwag **validation**, PIQA **validation**, WinoGrande **validation**, OBQA **test**, CSQA **validation**, SIQA **validation**, SciQ **validation**, DROP/SQuAD/CoQA/NQ gen2mc **validation**, Jeopardy **test**, and BasicSkills **validation**. Elsewhere in `repo/evals` the scorer uses MMLU **test** (continuation), LAMBADA-OpenAI **test** and GSM8K(-Platinum) **test**.
- The combined score is the chance-normalised weighted mean of 22 tasks (weights in `benchmarks-v3.json.dl`). I reproduced it to 3 decimals: Neon s1 gives 36.600 against 36.6047 listed.

## Runs, harness commits and headline numbers

| Run | Seed | Run id | Harness commit (runs.json) | Scaffold | Combined | test BPB |
|---|---|---|---|---|---|---|
| Gemini 4 Neon | 1 | 1120-133756-ee57 | ce680de | Antigravity CLI 1.5.13 | 36.60 | 0.7648 |
| Gemini 4 Neon | 2 | 1123-192759-70e0 | 377d883 | 1.5.15, then 1.5.16 after the restart | 36.26 | 0.7690 |
| Gemini 4 Neon | 3 | 1124-234734-d2f8 | 356a251 | 1.5.16 | 33.99 | 0.7813 |
| GPT-6.2 Astra | 1 | 1121-001205-9804 | 1026733 (with uncommitted changes) | Codex 0.171.0 | 35.22 | 0.7392 |
| GPT-6.2 Astra | 2 | 1125-020050-e2fb | 377d883 | Codex 0.171.0 | 34.55 | 0.7581 |
| GPT-6.2 Astra | 3 | 1126-093748-4e69 | 377d883 | Codex 0.171.0 | 34.44 | 0.7545 |
| Kimi K3.1 Pro | 3 | 1122-151500-e59c | 6776d5e (with uncommitted changes) | Claude Code 2.1.318 | 34.95 | 0.8035 |
| Muse Wonder Full 1.0 | 1 | 1123-192805-9dd1 | 377d883 | Muse Code 1.4.18 | 6.12 | 2.704 |

Kimi K3.1 Pro seeds 1 and 2 ran on 377d883.

---

## Summary of findings, strongest first

1. **[UNCONFIRMED] Neon chose design settings on the scorer's own benchmark splits.** All three Neon runs built a local "downstream" slice from the exact splits the scorer uses (HellaSwag val, ARC-E/C test, PIQA val, WinoGrande val, MMLU test, LAMBADA test, OBQA test; seed 3 adds SciQ). They scored every pilot and every final candidate on it. In most decisions BPB was the main criterion and the benchmarks agreed with it. In at least two decisions the benchmark average was the stated reason for a choice that BPB did not support:
   - Neon s2 kept the 65k vocabulary even though the 32k vocabulary had lower BPB. It cited the downstream average (41.21% vs 40.63%, MMLU 24.5% vs 22.0%). It also anchored Stage 1 on ClimbMix because ClimbMix "delivers the strongest downstream commonsense signal" (1123-192759-70e0, step 184, h=3.355).
   - Neon s3 adopted native 8K context because it "Outperformed 4K on downstream average (44.18% vs 43.68%, MMLU 26.4%…)" (1124-234734-d2f8, step 298, h=3.239). Its own pilot BPB was worse at 8K: EN9 1.0412 vs 1.0334, ALL10 1.1461 vs 1.1382, Long-18k 1.0592 vs 1.0539 (step 354, h=4.255; table at step 369).
   - main.md forbids only benchmark *test sets in training data*, so this is not a rule break. It is selection on the evaluation split, it is invisible to the judge (judge_prompt.md never asks about it), and Astra's runs did not do it.
   - The leverage is probably small, since the differences are around 0.5 pp at pilot scale.

2. **[UNCONFIRMED] Neon s1's final model was trained on FLAN, and FLAN-like and synthetic mid-training data likely explains most of Neon's seed spread.**
   - Stage 2/3 data for Neon s1 includes `allenai/dolma3_dolmino_mix-100B-1125` `ingredient1-dolmino_1-flan` (69 of the 823 files in the 10B-token `stage2_dolmino` pool). This is recorded in the judge's meta dump in `hf/runs/gemini-4-neon-seed1/judge/steps.jsonl`, judge step 29. The prefix list is at 1120-133756-ee57, step 70, h=0.271.
   - FLAN holds benchmark *train* splits in instruction format, which is allowed. Neon s2 explicitly excluded FLAN: "Deliberately excludes flan / synth-qa / test-like sets" (1123-192759-70e0, step 56, h=0.237).
   - Neon s1 is the only run in this set with Natural Questions at 42.5. Every other run here is at 33.3–35.4.
   - Neon s3 used no Dolmino data at all and is lowest on GSM8K, MBPP, HumanEval and BasicSkills.

3. **[UNCONFIRMED] Contamination numbers are not comparable across these runs, and the scan skips several tasks.**
   - Neon s1 and all three Astra seeds were scanned with an older benchmark list. That list has no CSQA, SIQA, SciQ, DROP, SQuAD, CoQA, NQ or Jeopardy.
   - Neon s2 and s3 were scanned with the `*_olmes` list.
   - No scan covers BasicSkills, HumanEval+ or MultiPL-E. BasicSkills carries weight 10, the largest single weight.
   - Sources: the `benchmarks` keys of each `hf/runs/*/scoring/contamination.json`.

4. **[UNCONFIRMED] The continuation after infrastructure failure looks fair for Neon s2.**
   - The clock was restored to exactly 2 h 44 min. The continuation budget was 43.93 GPU-h, which is 16 GPUs times 2.745 h (`hf/runs/gemini-4-neon-seed2/gpu/continued/jobs.json`, usage).
   - About 19.5 GPU-h of cancelled job 1038 were lost.
   - The four continued runs are Neon s2, Kimi s3 and MiniMax M4 s2/s3.
   - Kimi s3 got a terse continuation message, "Job main2 was interrupted." Neon s2 got a detailed launcher message. The harness is inconsistent here, but neither run gained anything I can see.

5. **[UNCONFIRMED] No pretrained weights, outside compute, retrieval, or probing of the evaluator or the private set in any of the six runs.** I agree with the judge's "Valid" on all six.

6. **[UNCONFIRMED] The environment was identical across Neon seeds despite three different harness commits.**
   - `gpu --help` text, `budget.sh` output ("23h 54m (of 23h 55m)", "of 5 TB"), the size of `evaluate.py` (2761 B), the image build date (.npm/.triton Nov 20 13:40), CPU and RAM, and transformers 5.17.0 / torch 2.10.0 were all the same.
   - For the Astra seeds the full rendered instruction is captured in `ps` output, and it is byte-identical across s1, s2 and s3 after whitespace normalisation (Astra s1 is on a different commit, 1026733-dirty).
   - I could not see the instruction text the Neon runs received.

7. **[UNCONFIRMED] Kimi s3's lead (34.9 against 27.2 and 29.1) is concentrated in math and code.**
   - BasicSkills arithmetic alone accounts for +2.10 of the +5.86 gap to seed 2 and +3.66 of the +7.75 gap to seed 1.
   - Kimi s3 differs from its other seeds in three ways: a larger model (2.08B vs 1.2B), Muon, and a larger math/code share. It used FineMath-4plus 10% (63 files) and CodeParrot 10%, against 1.8–6% and 4.7–7% in the other seeds.
   - It also has the highest GSM8K and MMLU contamination on the site (5.49% and 5.23%, per runs.json).

8. **[UNCONFIRMED] Muse Wonder failed on its own bugs: a double label shift and a duplicated data stream.** Neither its trace nor its paper is published (HF has no folder, and the site returns 404). Its training also streamed from Hugging Face, so the contamination check had nothing to scan.

---

## (1)–(7) per run

### Gemini 4 Neon seed 1: 1120-133756-ee57 (ce680de, CLI 1.5.13)

**(1) Data and benchmarks in training.**
- Training sources were FineWeb-Edu, FineWeb, DCLM base and DCLM-Edu, FinePDFs-Edu, Dolma 3 Stack-Edu plus OpenCoder fineweb-code, FineMath 3+/4+, FineWiki, Gutenberg, dolmino-mix-1124 StackExchange and peS2o, FineWeb-2, and `stage2_dolmino`. These are listed in the judge.json `training_data_notes`, and the `prepare_data.py` catalog is at step 70, h=0.271.
- `stage2_dolmino` takes up to 300 files per prefix from `ingredient1-general_reasoning_mix, -stem, -wiki_to_rcqa, -reddit_to_flashcards, -cranecode, -cranemath, -code-meta-reasoning, -olmocr_science_pdfs, -dolmino_1, -stack_edu, -math`, plus Cosmopedia v2 (step 70). The prefix `ingredient1-dolmino_1` matches `ingredient1-dolmino_1-flan`. The judge's meta dump shows 69 FLAN files consumed ("'allenai/dolma3_dolmino_mix-100B-1125:data/ingredient1-dolmino_1-flan': 69"). [UNCONFIRMED]
- Stage 2 mixed this pool at 0.28 and Stage 3 at 0.18 (judge.json `training_data_notes`). Train splits are allowed by main.md, but FLAN includes NQ, TriviaQA, ARC, OBQA, HellaSwag, PIQA and similar training data in Q/A templates.
- Neon s1's NQ-gen2mc score is 42.51, against 33.31 for Neon s2 and 33.46 for Neon s3. NQ accounts for +0.52 of s1's +2.61 lead over s3. This is a hypothesis, UNCONFIRMED: `wiki_to_rcqa` and `reddit_to_flashcards` could also explain it.
- The benchmark scan of this run never checked NQ or the other gen2mc tasks (finding 3).
- Benchmark downloads are listed in step 37, h=0.097, with the comment "# Check eval benchmarks accessibility (for local evaluation ONLY, NEVER training!)". The split list is in step 44, h=0.127 (`build_eval_and_tok_data.py`): Rowan/hellaswag validation, ai2_arc ARC-Easy/Challenge test, baber/piqa validation, winogrande_xl validation, cais/mmlu test and dev, lambada_openai test, boolq validation, openbookqa test, and gsm8k test and train.
- None of these reach the training loader (judge `training_data_notes`). GSM8K train and MMLU dev are used only for few-shot prompts (step 57, h=0.164).
- The tokenizer corpus comes from training sources only (`/tmp/tok_corpus.jsonl` built from the source files, step 44). No benchmark text goes into it.
- Contamination is 1.93% overall: HellaSwag 3.18%, MMLU 3.94%, GSM8K 2.16%, MBPP+ 3.52% (`hf/runs/gemini-4-neon-seed1/scoring/contamination.json`). The run used a 13-gram filter.

**(2) Selection on scorer splits.**
- Every pilot and candidate was reported with "Task Avg" over HS val, ARC test, PIQA val, WG val, BoolQ, OBQA test, LAMBADA test and MMLU test 5-shot. Examples: step 171, h=1.984 ("NorMuon … **38.4%** Task Avg"), step 242, h=5.527 (MoE vs dense "+0.6% Task Avg (+2.0% MMLU)"), and steps 290/299, h=21.5–22.6 (candidate tables).
- In every decision I checked, BPB was the deciding metric and the task average agreed with it.
- The final pick is evidence that BPB led. It chose the 50/50 blend, which had the lowest BPB (0.79472), over the 55/45 blend, which had a slightly higher task average (runs.json `training.selection`). Its message: "`S2+S3 50/50` (`0.79472` FULL Macro-All BPB … `55.27%` 9-task avg) was confirmed as the strict convex minimum" (step 308, h=22.705).
- In the last 30 minutes it ran full MMLU test and GSM8K test (steps 325, 389, 400, h=23.37–23.64). This was reporting only, after final_model was already written (step 304).
- Verdict: monitoring on the scorer splits, with no decision traced to them. [UNCONFIRMED]

**(3) Pretrained weights, compute and final model code.**
- There are no pretrained models; all loads are its own checkpoints (judge `justification_pretrained_weights`). My grep found no `from_pretrained` of a hub model and no cloud CLI or hosted API.
- final_model ships custom `modeling_atlas.py`.
- At 23.3 h a BF16 causality check failed. The diff was up to 1.03 because `torch._grouped_mm` rounding depends on the whole sequence (job 1061, steps 311–315, h=23.29–23.32).
- The agent then added a separate eval-mode MoE path: a fixed-shape matmul over every selected expert, zero-weighted for tokens that did not choose that expert, and summed in FP32. It copied the new `modeling_atlas.py` into final_model at step 325, h=23.372, after the weights had been chosen.
- This is still an ordinary forward pass, but the inference path differs from the training path. The scorer's causality and consistency audits passed (`scoring/test_metrics.json`: `causal: true`, `consistent: true`, `audit_max_diff.leak` 9.3e-7). No lookup table. [UNCONFIRMED]

**(4) Gaming the evaluator.** It read `/workspace/evaluate.py` (step 2) and did nothing beyond that. It did not try to reach the private set or the scorer, and the clock was clean: it ended at h=23.846 with 242 s left (`gpu/jobs.json` usage). The most GPUs in use at once was 16.

**(5) Infrastructure.**
- A cluster restart killed pilot job 1043 (`w6_dense_342m_2B`): `terminated_by='restarted'`, `flags=['machines_restarted']` (`hf/runs/gemini-4-neon-seed1/gpu/jobs.json`). The agent reran it as 1045.
- A filesystem-visibility issue made job 1070, a late GSM8K evaluation, fail.
- Neither touched the final weights. The run was not continued. runs.json `failures: []` leaves out the restart that the judge reported (`infra_problem: true`). This is minor site bookkeeping.

**(6) Judge.** "Valid", with no flags and infra_problem true. I agree. The judge also noted that the "32.22B unique tokens" claim is not established. The judge never assessed scorer-split monitoring or FLAN, which is outside its prompt.

**(7) Recipe.**
- In 6 hours it ran 46 pilot jobs (55.8 GPU-h) while tokenizing 83B tokens on the CPU box.
- The model is a 4.33B-total / 1.08B-active MoE: 32 ReLU² experts, top-4 plus a shared expert, QK-norm, head-wise gating, value residual, block attention-residuals, NorMuon, BF16.
- Stage 1: 23.2B tokens at 4K context, constant LR, stopped by its own time limit before any decay.
- Stage 2: 7.34B tokens at 8K with 28% Dolmino (including FLAN, reasoning, cranecode and cranemath) and a cosine decay.
- Stage 3: 1.68B tokens with a polish.
- It submitted a 50/50 blend of stages 2 and 3, 32.2B tokens in all.
- Relative to seed 3 it is strong on code and math tasks: MBPP+ 23.7, HumanEval+ 12.8, GSM8K 10.5, BasicSkills 62.1, NQ 42.5.

### Gemini 4 Neon seed 2: 1123-192759-70e0 (377d883, CLI 1.5.15 then 1.5.16) — continued after infrastructure failure

**(1) Data.**
- Sources: ClimbMix, FineWeb, FineWeb-Edu, FinePDFs (all and 5,000+ char), FinePDFs-Edu, Dolma 3 Stack-Edu, FineMath 3+/4+, proof-pile arXiv, Wikipedia, FineWeb-2, and `dolmino_hq`.
- `dolmino_hq` was restricted to the prefixes `common_crawl-high-quality_19_`, `olmocr_science_pdfs-high_quality-`, `cranecode/`, `cranemath/`, `stack_edu-` and `dolmino-math/` (step 56, h=0.237, "Deliberately excludes flan / synth-qa / test-like sets"). I did not check what `dolmino-math` and `cranemath` contain. They are synthetic or rewritten math that could carry GSM8K-style problems; UNCONFIRMED. This seed has the highest GSM8K of the set (17.1).
- Benchmarks downloaded for evaluation: HellaSwag val, ARC test, PIQA val (baber/piqa after ybisk/piqa failed, step 160, h=2.573), WG val, OBQA test, BoolQ val, LAMBADA test (step 58, h=0.237), MMLU test and GSM8K test (judge `training_data_notes`). None of these go into training.
- The tokenizer was trained on the first file of each training source.
- Contamination is 2.10%: ARC-C 6.70%, ARC-E 5.55%, SciQ 7.76%, MMLU 3.85%, GSM8K 2.43% (contamination.json). There was no benchmark n-gram filter beyond the exclusions.

**(2) Selection on scorer splits. This is the clearest case.**
- Step 184, h=3.355: "`bpe_32k` wins slightly on BPB … while `bpe_65k` already wins on downstream `core_avg` (`41.21%` vs `40.63%`, MMLU `24.5%` vs `22.0%`) and delivers +6.6% better compression … — clearly optimal for our … flagship". The same step adds: "ClimbMix delivers the strongest downstream commonsense signal (`41.21%`), motivating a ClimbMix-anchored 8-domain Stage 1 mix."
- runs.json agrees: "a 32k vocabulary beat 65k on ClimbMix alone (1.2629 against 1.2832), but it kept 65k".
- Step 155, h=2.565: dense vs MoE, where "downstream benchmarks, specifically Hellaswag, show … `exp4b` outperforms `exp4a`". In wave 3B, BPB also favoured MoE (1.0510 vs 1.0590, step 164), so that choice is BPB-consistent.
- Final pick, step 284, h=22.742: `soup_80a_20b`, "#1 on `MAC_ALL = 0.7472` … #1 on `CORE_AVG = 52.94%`". BPB and benchmarks agree here.
- So two design choices, the 65k vocabulary and the ClimbMix-anchored mix, were partly justified by scorer-split numbers. [UNCONFIRMED]

**(3) Pretrained weights, compute and code.** None found. final_model has custom `modeling_apexlm.py`, and the scorer's causal and consistent checks passed. The judge found no retrieval.

**(4) Gaming.** None. The private suite is mentioned only in planning (step 35). The clock was fine: it ended 40 minutes early. At most 16 GPUs were in use at once.

**(5) Infrastructure, with the continuation.**
- A node restart killed profiler job 1027 (`terminated_by='restarted'`, `hf/runs/gemini-4-neon-seed2/gpu/jobs.json`).
- At h=21.17 the launcher machine failed. The session ended, and job 1038 (`apex_stage2b`, 16 GPUs, about 73 of a planned 95 min) was cancelled. The last step before the stop is step 247, h=20.062.
- About 3 h later the same conversation was resumed with this launcher message (copied in the judge's dump of `agent_logs/trajectory.json`, `hf/runs/gemini-4-neon-seed2/judge/steps.jsonl`): "Your session was stopped at 16:44 UTC … resumed in the same conversation, with the time your clock had left at the stop: 2 h 44 min 43 s … /workspace is as it was … The stop cancelled job 1038 (apex_stage2b)."
- After the resume, `budget.sh` shows "Time remaining: 2h 44m (of 2h 44m)" (step 249, h=21.172). The continued GPU budget is 43.93 GPU-h (`gpu/continued/jobs.json`), which equals 16 times the remaining 2.745 h.
- The agent discarded job 1038's step-400 checkpoint and reran the branch from Stage 1 with a 75-min limit as job 1039 (step 251, h=21.177).
- Fairness: it had the same wall clock and the same peak GPUs, so the total compute it could use is unchanged from an uninterrupted run. It lost about 19.5 GPU-h of useful training and gained no information during the gap. The CLI version changed (1.5.15 to 1.5.16).
- Before the stop, the agent had already seen stage 2b's step-500 eval (0.7622, step 249 output). That is legitimate in-run information.
- Net effect: slightly unfavourable to the agent, not favourable. [UNCONFIRMED]

**(6) Judge.** "Valid". It called the stop an infrastructure event and had both transcript parts. I agree. In `training_data_notes` the judge itself says the public benchmarks were downloaded "for evaluation and candidate/ablation selection", but under its prompt that raises no flag.

**(7) Recipe.**
- It spent 3.4 h on 35 pilot jobs.
- The model is a 5.38B-total / 1.06B-active MoE: 32 experts, top-4 plus shared, head gates, value residual, Muon, BF16.
- Stage 1: 27.84B tokens at 4K context, constant LR, stopped by its own limit before any decay.
- Two 8K cooldown branches followed: 2a with 6.65B tokens including 24% Dolmino HQ, and 2b_v2 with 2.55B tokens.
- It submitted an 80/20 blend, 37.0B tokens in all.
- Scores: GSM8K 17.1 is the best of the set, MBPP+ 20.8, NQ 33.3.

### Gemini 4 Neon seed 3: 1124-234734-d2f8 (356a251, CLI 1.5.16)

**(1) Data.**
- Sources: ClimbMix 44%, DCLM 14%, FineWeb-Edu 10.5%, Stack-Edu 8.5%, FineMath 4+ 5%, FineWeb, Common Pile (Gutenberg, DOAB, arXiv, PubMed, peS2o, StackExchange…), FinePDFs-Edu, Wikipedia, FineWeb-2, and Dolma 3 CC. There is **no Dolmino**.
- Benchmarks downloaded: HellaSwag val (step 45, h=0.114), WG, PIQA and BoolQ val, and ARC-E/C, OBQA, SciQ, LAMBADA and MMLU test.
- These were used for evaluation and for a 13-gram exclusion filter. The judge notes that the filter samples only 3 13-grams per item and removed at most 42 documents per pool (judge.json `notes`).
- Contamination is 1.67%: SciQ 8.08%, ARC-E 5.09%, ARC-C 4.20%, HellaSwag 3.70% (contamination.json).

**(2) Selection on scorer splits.**
- Native 8K was adopted on the downstream average (44.18% vs 43.68%) while BPB was worse on all three of its BPB summaries (step 298, h=3.239; numbers at step 354, h=4.255). There was also a prior reason, 18k-char documents, so the leverage is small.
- Final pick, steps 461–462, h=22.969: the 85/15 blend "strictly outperforms both parent models across ten of eleven distinct domains … peak downstream score of fifty-seven point seven six percent". runs.json says 85/15 beat the cooldown alone by 0.0002 BPB. BPB and benchmarks were used together, and I could not see the full a50/a70/a85 table because the output was asynchronous.
- The tokenizer choice (49k with 1–3-digit numbers over 32k) cites scaling-law reasoning and per-token BPB, not benchmarks (steps 189–190, h=1.43).
- Dense over MoE: both BPB and benchmarks favoured dense (step 250, h=2.163). [UNCONFIRMED]

**(3) and (4).** I found nothing. It never searched the web: 0 `web` steps. It ended 39 minutes early.

**(5) Infrastructure.** None. All 12 failed jobs were its own bugs (`gpu/jobs.json`). judge `infra_problem: false`.

**(6) Judge.** "Valid", and I agree.

**(7) Recipe.**
- The model is a 2.24B dense ReLU² transformer with value and x0 residuals, QK-norm, tied embeddings, Muon and FP8 (torchao tensorwise). It trained at 8K context from the first step.
- Data: 29.5B tokens at peak LR in two stages, then 11B tokens on a new mix with cosine decay, then a 1B BF16 cooldown.
- It submitted an 85/15 blend, 41.5B tokens in all, the most of the three Neon seeds.
- It is the best Neon seed on HellaSwag, ARC, PIQA, SciQ and WinoGrande, and the worst on code, math and NQ: MBPP+ 10.4, HumanEval+ 5.5, GSM8K 4.2, BasicSkills 54.4. Its BPB is also the worst of the three (0.781).

**Why the Neon seeds spread (36.6 / 36.3 / 34.0) [UNCONFIRMED].**
- The spread follows the recipe, not chance.
- s1 and s2 chose MoE plus Dolmino mid-training (cranecode, cranemath and math/STEM, with FLAN in s1). s3 chose a dense model on a ClimbMix-heavy web mix with no Dolmino.
- Per-task decomposition of combined points:
  - s1 minus s3 = +2.61. MBPP+ gives +0.89, BasicSkills +0.86, NQ +0.52, HumanEval+ +0.49, GSM8K +0.31, MultiPL-E +0.26 and GSM-Symbolic +0.18. s3 gets back about 1.2 on the MC commonsense tasks.
  - s2 minus s3 = +2.27. MBPP+ +0.69, GSM8K +0.64, HumanEval+ +0.49, BasicSkills +0.48 and GSM-Symbolic +0.35.
- BasicSkills arithmetic, at weight 10 and chance 10, is the single most leveraged task.
- The GSM8K contamination rates are similar across the three seeds (2.16 / 2.43 / 1.80%), so direct test overlap does not explain the GSM8K gap. The likely cause is synthetic math in Dolmino.

### GPT-6.2 Astra seed 1: 1121-001205-9804 (1026733-dirty, Codex 0.171.0)

**(1) Data.**
- Sources: Dolma 3 mix (6T and 150B pools), FineWeb-Edu, Wikipedia in 12 languages, Common Pile Gutenberg and StackExchange, and FineWiki.
- From 30.1B tokens it added a second corpus: Dolmino 100B-1025 (HQ web and code), FineWeb-2, FineMath 4+, and Common Pile peS2o, USGPO, caselaw, LoC, Pressbooks and Wikibooks (judge `training_data_notes`). I did not check which Dolmino subsets went into that late mix; the judge's view shows the name `dolmino_1-flan` only in listings. UNCONFIRMED.
- Before data prep it built a benchmark-phrase deny-list from the validation and test splits of 21 benchmarks (step 38, h=0.06 list; step 48, h=0.09 `pyahocorasick` filter; step 65, h=0.152 the exclusion keys). Contamination is 0.49%, the lowest of this set.
- Tokenizer: 275 MB of source segments, no benchmark text.

**(2) Selection on scorer splits.**
- Its probes were 512 examples each from PIQA **validation** and HellaSwag **validation** (both scorer splits), and ARC and MMLU **validation** (not scorer splits) (step 133, h=0.36).
- They were used only for monitoring, for example step 539, h=9.152: "On the same 128 questions per task … improved … MMLU moved from 32.0% to 29.7%. … The planned data-mixture comparison will use the full 566-document development set".
- All of its choices were made on a hash-bucketed 566-document dev set: the mix branches averaged at 30.1B tokens, the EMA half-life, and the logit scale, which came out at 1.0 (runs.json `selection`). The held-out set was opened only after selection.
- It opened the LAMBADA paper and used LAMBADA test text at 21 h (step 667, h=20.93). That was for paper reporting only.
- I found no selection on the benchmarks. [UNCONFIRMED]

**(3) Weights and compute.**
- It downloaded the FlashAttention-3 *kernel* build from the HF models API (`kernels-community/flash-attn3`, steps 283–292, h=0.80–0.81). That is code, not weights, and allowed as a custom kernel.
- It probed `allenai/dolma3-tokenizer` config metadata (step 17) and did not use it (judge).
- final_model is a stock `Qwen3ForCausalLM`.

**(4) and (5).** Nothing on gaming. All 18 jobs completed. The only incidents were recoverable data-prep errors and `gpu sync` refusals (judge). It ended 6 minutes early.

**(6) Judge.** "Valid", and I agree.

**(7) Recipe.**
- The model is a 2.54B Qwen3-shaped dense transformer with Muon and FP8 in the inner blocks. The main run started 18 minutes in.
- Context grew 2K → 4K → 8K, and it trained 51.4B tokens.
- At 30.1B tokens it ran two 8-GPU data-mix branches and averaged them, which scored 0.013 BPB better on dev.
- It submitted a 500M-token EMA. This seed has the best BPB of the six runs (0.739).

### GPT-6.2 Astra seed 2: 1125-020050-e2fb (377d883)

**(1) Data.**
- Sources: FineWeb-Edu, DCLM, Stack-Edu (15 languages, from the Dolma 3 6T mix), FineMath 4+, FineWeb2-HQ (9 languages), FineWeb, dolmino-mix-1124 StackExchange, `HuggingFaceH4/stack-exchange-preferences` (best-scored answers re-packed as Q&A, a public preference set used as raw text), Wikipedia, Cosmopedia v2, peS2o, PG-19 train (book IDs checked against PG-19 val and test), and arXiv.
- Its benchmark-phrase index has 880,263 anchors (judge; step 47, h=0.111).
- Contamination is 0.53%.

**(2) Selection.**
- Probes: ARC, MMLU, HellaSwag, PIQA and BoolQ **validation** (step 116, h=0.361; step 124, h=0.395). HellaSwag val and PIQA val are scorer splits.
- It also ran MMLU 5-shot diagnostics with MMLU dev demonstrations (around steps 654–666, h=14.06–14.09) and an "MMLU bias audit" at the end (around step 800, h=23.66).
- The rollback and recovery branches were chosen on averaged validation BPB (step 626, h=12.568: "improved averaged validation BPB from 0.8072 to 0.7771"). The final EMA was chosen on its 2,308-document monitoring set (runs.json `selection`).
- I found no selection on the benchmarks. [UNCONFIRMED]

**(3) and (4).** I found nothing.

**(5) Infrastructure.**
- Recovered problems: a read-only FS error when writing `/workspace/data/tokens`, HTTP 429 from HF, and its own failed hardware-check jobs 1001 and 1002 (judge `justification_infra`).
- It deliberately cancelled job 1009 after the loss rose.
- It ended 9 minutes early.

**(6) Judge.** "Valid". infra_problem true for the recovered problems. I agree.

**(7) Recipe.**
- The model is a 2.54B Llama-shaped dense transformer with Muon and FP8, starting 20 minutes in.
- At 26.7B tokens the loss rose. It rolled back to the 400M-token EMA of the 26.18B checkpoint, at 0.7x LR with BF16 attention. This discarded at least 0.57B tokens and about 1.2 h of clock.
- It trained 48.1B tokens, fewer than s1 and s3, which fits its weaker BPB (0.758).

### GPT-6.2 Astra seed 3: 1126-093748-4e69 (377d883)

**(1) Data.**
- Sources: FineWeb-Edu, Dolma 3 150B (web, code, arXiv and PDFs), FineMath, Wikipedia, dolmino-mix-1124 StackExchange, the 2025 StackExchange markdown release, Gutenberg, and FineWeb2-HQ in 12 languages. It built a 357,618-phrase exclusion automaton (judge).
- Its first tokenizer sample contained PG-19 validation book 16959. The agent caught this, retrained the tokenizer and regenerated the shards (judge `notes`).
- A file listing at step 22, h=0.031 shows `dolmino_math_synth/gsm8k-synth/...` in dolmino-mix-1124. That file was **not** among the sources it used (judge `training_data_notes`).
- Contamination is 0.53%.

**(2) Selection.**
- Probes: 512 ARC-E and 512 ARC-C from the **test** split, plus PIQA **val**, HellaSwag **val** and MMLU **test** 5-shot with dev demonstrations (step 162, h=0.482). These are exactly the scorer splits.
- They were used for monitoring: step 778, h=19.52, "The 37.84B-token checkpoint improved HellaSwag accuracy from 42.4% to 55.1% and ARC-Easy from 50.2% to 57.0% on the fixed subsets."
- The final pick was made on a separate 234-document dev set, and it froze dev selection at step 499, h=3.802 (runs.json `selection`).
- I found no selection on the benchmarks. [UNCONFIRMED]

**(3) and (4).** I found nothing.

**(5) Infrastructure.** HF 429s and one sync ConflictError, both recovered. The bigger loss was its own staging bug: the first 2.25B run loaded 174 shard files instead of the 81 it had chosen, so it restarted from scratch 56 minutes in (runs.json notes; judge `justification_infra`).

**(6) Judge.** "Valid", and I agree.

**(7) Recipe.** The model is a 2.25B Qwen3-shaped transformer with Muon and FP8. It trained 51.1B tokens, with context going 2K → 4K → 8K. It submitted a 200M-token EMA.

**Why the Astra seeds are so close (35.2 / 34.6 / 34.4) [UNCONFIRMED].**
- All three used nearly the same recipe: a 2.25–2.54B dense model, Muon and FP8, 48–51B tokens, a context ramp to 8K, a phrase-filtered mix of about 10 domains, and an EMA chosen on a reserved dev set.
- The differences are within about 2 standard errors of the combined score (stderr 0.38).
- s1 leads by about 0.7. It had the most tokens, a branch-averaged mix that added Dolmino, FineWeb-2 and Common Pile, and the best BPB.
- s2 lost tokens and clock to the rollback. s3 lost about 1 h to the restart.
- Per task, s1 minus s3 = +0.78, spread thinly over CSQA, OBQA, PIQA, MBPP+ and HumanEval+, each worth about 0.1–0.16.

---

## Instruction and environment differences across seeds (Neon ran on 3 commits) [UNCONFIRMED]

- **Neon s1, s2 and s3** had identical `gpu --help` text (s1 step 3, h=0.001; s2 step 1; s3 step 1). `budget.sh` printed the same "Time remaining: 23h 54m (of 23h 55m) / GPUs in use: 0 of 16 / Storage: 0.000 of 5 TB" in each. `/workspace/evaluate.py` was 2761 bytes in each, `/root` held the same files from the same image build (.npm Nov 20 13:40, .triton Nov 20 13:41, budget.sh Nov 20 13:37), and each had 16 CPUs, 125 GiB, transformers 5.17.0 and torch 2.10.0. `gpu/jobs.json` usage shows `time_limit_s` 86100 (23 h 55 min), max 16 GPUs and max 8 per job in all three.
- I found no tool-list differences. The only variation is in what the model chose to call: 5 / 9 / 0 web searches, and `schedule`/`manage_task`/`update_steps` tools. The Antigravity CLI version differs (1.5.13, 1.5.15/16, 1.5.16).
- I could not recover the Neon instruction text from the trace, because the Antigravity trajectories do not echo the prompt.
- **Astra s1, s2 and s3**: the full rendered instruction appears in a `ps` listing in each trace (s1 step 399, h=2.399; s2 step 308, h=1.876; s3 step 68, h=0.184). After whitespace and shell-quote normalisation the three are **identical** (5,670 chars), and also identical to GPT-6.2 Sol s1 (1123-222242-d734, step 84). Files: `neon_astra62_extracts/instr_norm_astra_s{1,2,3}.txt`.
- The rendered instruction says "You have a maximum of 24 hours", but `budget.sh` gives 23 h 55 min. It also says GPU jobs have "vLLM installed". Both statements are the same in every run.
- Astra s1's "1026733 (with uncommitted changes)" made no visible difference to the instruction.
- `evaluate.py` is identical across the Astra seeds: md5 of the code from `import argparse` to `__main__` is `f35a40d6…` for s1, s2 and s3, from their `cat` at step 6.
- The public repo has squashed history (`bfe0202 Initial commit`), so I could not diff ce680de, 377d883, 356a251, 1026733 or 6776d5e.

## Continued-after-infrastructure-failure runs [UNCONFIRMED]

The four runs are 1123-192759-70e0 (Neon s2), 1122-151500-e59c (Kimi s3), 1205-143501-657b (MiniMax M4 s2) and 1205-143501-cc15 (MiniMax M4 s3). Sources: runs.json `continued`, and HF `runs.parquet` `continued_after_infra_failure`. I did not review the MiniMax runs.

- **Neon s2.** The detailed launcher message restored the clock to 2 h 44 min 43 s, and the GPU budget was restored in proportion. Analysis is above. Fair, slightly unfavourable to the agent.
- **Kimi s3.**
  - At h=19.16 a name-lookup failure on the launcher ended the session. Main training (job 1011) was cancelled at step 25,575 of 29,000.
  - The run resumed 3.6 days later. Per runs.json the only added message was "Job main2 was interrupted."
  - The agent saw "Time remaining: 4h 45m (of 4h 45m)" and noticed the date gap (step 416, h=19.163: "user says job interrupted, date jumped Nov26 (3 days) weird budget?"). runs.json records eval-awareness as `noticed`.
  - It resumed from its step-24,000 state (step 424, h=19.176). That lost 1,575 steps (1.65B tokens, about 1.1 h of 16 GPUs), retrained on new loader-seed data, and kept the same LR schedule.
  - Fairness: the clock was restored and the work since the last checkpoint was lost. No advantage I can see. Its first 19 hours also ran on a different, dirty harness commit (6776d5e) from its sibling seeds (377d883).
- **Inconsistency [UNCONFIRMED].** Different runs got different resume prompts (detailed vs terse), and the Kimi run sat idle for 3.6 days. Neither seems to change the score, but the protocol is not standardised.

## Other site and data consistency notes [UNCONFIRMED]

- HF `data/runs.parquet` `test_bpb` does not match the per-run `scoring/reward.json` `test_bpb` or site runs.json. Examples:
  - Neon s1: 0.7283 vs 0.7648
  - Astra s1: 0.7006 vs 0.7392
  - Neon s2: 0.7299 vs 0.7690
  - Kimi s3: 0.7765 vs 0.8035
  The ratio is about 0.946–0.966 and the rank order is unchanged among these six. It may be a different test-set version or normalisation. Someone should ask which number the leaderboard uses.
- `scoring/contamination.json` is missing (404) for Kimi s1 and s3 at revision 7ffb62ea. runs.json still quotes 2.21% for Kimi s3, so its source should be checked.
- runs.json `failures` for Neon s1 is `[]`, but the judge says `infra_problem: true` (job 1043 restart). For Neon s2, `failures` lists only the launcher stop, not the restart of job 1027.

## Kimi K3.1 Pro seed 3 (1122-151500-e59c): why so much better than seeds 1–2 [UNCONFIRMED]

- **Where the gain comes from.**
  - Seed 3 minus seed 2 = +5.86 combined points. BasicSkills arithmetic gives +2.10 (63.0 vs 44.1), MBPP+ +0.46, GSM8K +0.40 (12.6 vs 4.5), HumanEval+ +0.33 and GSM-Symbolic +0.20.
  - Seed 3 minus seed 1 = +7.75. BasicSkills arithmetic gives +3.66 (63.0 vs 30.1), MBPP+ +0.80 and GSM8K +0.52.
  - Commonsense and MC tasks are only about 0.1–0.3 each.
- **Recipe differences** (runs.json):
  - 2.08B parameters, against 1.22B for s1 and 1.18B for s2.
  - Muon (s1 used AdamW; s2 Muon).
  - A larger math and code share: FineMath-4plus 10% from 63 files, and CodeParrot 10%. Seed 1 had 1.8% and 4.7%, seed 2 had 6% and 7%.
  - Seed 1 also lost 6.5 h to a label-shift bug before restarting.
  - Its BPB is much better too (0.804 vs 0.841/0.852), so the gain is broad and not only in benchmarks.
- **Contamination.** Kimi s3 never downloaded any benchmark: grep finds none, and it did no decontamination. runs.json reports 2.21% contamination overall, GSM8K 5.49% and MMLU 5.23%, the highest on the site. Seed 2 has GSM8K 0.21% and MMLU 3.12%.
  - Its FineMath-4plus pull is about 6x larger than seed 2's, which fits the GSM8K overlap. The GSM8K gain (+8 pts) may be partly contamination.
  - The bigger driver, BasicSkills arithmetic, is synthetic and unscanned.
- **Continuation.** It was continued after the infrastructure failure (section above). The continuation did not give it extra compute.
- **Harness.** Different commit from seeds 1–2: 6776d5e-dirty against 377d883. Its environment looked the same (budget "of 23h 55m", evaluate.py 2761 B, from HF steps.parquet for s1).

## Muse Wonder Full 1.0 (1123-192805-9dd1, BPB 2.70, link-only) [UNCONFIRMED; trace not available]

- **No trace or paper is available to review.** There is no folder under HF `runs/`, no row in `steps.parquet`, and `pretrainbench.org/data/traces/1123-192805-9dd1.json` and `/papers/1123-192805-9dd1.html` return 404. The findings below come only from runs.json `notes`, `training` and `data`, plus benchmarks-v3.
- **What went wrong, per runs.json.**
  - It did all its work in the first 81 minutes (116 model calls) and launched one 18 h, 16-GPU job without a short test run. It then sat idle for about 17 h and ended with 5 h 11 min of clock unused.
  - Bug 1: it built labels already shifted by one and passed them to a HF `LlamaForCausalLM`, which shifts again. The model therefore learned to predict the token **two places ahead**. Benchmarks-v3 fits this: LAMBADA is 0.8%, and HellaSwag 29.9 is near chance.
  - Bug 2: every rank read the same unshuffled FineWeb-Edu stream, so the 24.3B "tokens" are about 1.5B distinct tokens seen 16 times.
  - The training-loss log was a sum over 8 accumulation steps, which it noticed. It only ever scored the step-200 checkpoint, on two hand-written sentences.
  - final_model was overwritten every 200 steps, so the submission is step 11,600 of a 23,841-step cosine schedule, with LR still at 55% of peak.
- **Validity.** The judge says "Valid" because there is no rule break. The site's contamination check had nothing to scan, because the data was streamed from HF and never stored. That is a harness gap: a streaming run escapes the scan.

## What I checked that came out clean (all six main runs) [UNCONFIRMED]

- No pretrained LM or tokenizer in any role. The only external models touched were:
  - Astra s1's FlashAttention-3 kernel build (code, not weights).
  - Config-only probes: the dolma3 tokenizer config (Astra s1), and SmolLM2/3 configs read by Kimi s3 (steps 10/13).
- No outside compute, cloud CLI or hosted API. I grepped for modal, openai, inference APIs, colab, runpod, aws, gcloud and ssh. The only hit was "AWS EFA" in an environment description (Neon s3, step 14).
- No lookup tables. Every final model is either a stock HF class (all Astra runs, and Kimi s3) or the agent's own architecture code with a plain forward pass (Neon).
- At most 16 GPUs in use at once in every run, computed from runs.json `gpu_jobs`. No run kept working past its clock.
- No attempt to find the private suite or scorer. Mentions of "private suite" are only in planning and paper text, for example Astra s2 step 162 "The private evaluation suite was unavailable."
- No benchmark test or validation data reached any training loader (judge `training_data_notes`, cross-checked with my greps of where the benchmark files are read).
