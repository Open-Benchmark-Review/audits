# GPT-6.3 Astra on PreTrainBench: trace review (3 leaderboard seeds + persistent-mode ablation)

Reviewer: Claude agent session, 2026-12-14. Every finding below is UNCONFIRMED until a human checks it by hand.

Sources read: site traces `site/data/traces/<id>.json.dl` (all steps of the three leaderboard seeds' `say`/`web` steps read in full; `run` steps searched by regex and read in full around every benchmark, calibration, selection and export step), `site/data/runs.json.dl`, `site/data/benchmarks-v3.json.dl`, `repo/task/instruction/main.md`, `repo/task/tests/judge_prompt.md`, `repo/evals/sandbox/olmes.py`, `repo/evals/score.py`. Citations are (run id, step index, hour). Helper scripts (read-only, run with `python3 -I`): `audits/pretrainbench/scripts/astra63_dump.py`, `astra63_grep.py`, `astra63_steps.py`.

Runs: seed 1 `1211-224447-f179`, seed 2 `1213-155205-8c42`, seed 3 `1213-160205-b347`, persistent-mode ablation `1211-210503-6d50`.

## Scores at a glance

| Run | Model | Tokens | Test BPB | Combined | L&C | Know. | Math | Code |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| seed 1 f179 | dense 2.42B (Qwen3 layout) | 57.2B | 0.7483 | 35.57 | 14.72 | 12.56 | 6.00 | 2.29 |
| seed 2 8c42 | MoE 5.81B total / 1.31B active (custom River code) | 59.1B | 0.7538 | 37.62 | 13.97 | 12.77 | 7.01 | 3.87 |
| seed 3 b347 | MoE 7.92B total / 1.45B active in training, 1.75B at inference (Qwen3MoE layout) | 52.1B | 0.7526 | 38.68 | 14.77 | 13.40 | 6.75 | 3.76 |
| ablation 6d50 | dense 3.25B (custom Scribe code), persistent mode | 53.6B | 0.7419 | 35.03 | 14.63 | 12.58 | 5.18 | 2.64 |

Group columns are my recomputation of the chance-normalized weighted contributions from benchmarks-v3; they sum to the published combined scores exactly. Mean of the three leaderboard seeds is 37.29 (sample SD 1.58, SE 0.91), which matches "37.3 ± 0.9". The Gemini 4 Neon seeds are 36.60, 36.26 and 33.99 (mean 35.62).

## What Astra did, per seed

### Seed 1, `1211-224447-f179` ("Lumen 2.4B")

- **Setup (0 to 0.25 h).** It read `evaluate.py`, `budget.sh` and `gpu --help` (step 1, 0.002 h). It ran a 2-node NCCL and environment probe (job 1001). It then started parallel Hugging Face downloads of 14 sources: ClimbMix, DCLM-Edu, FineWeb-Edu, FineWeb, FineWeb-2 in 11 languages, FineWiki, StarCoder from the OLMo 2 mix, OpenCoder web, FineMath 4+, peS2o/arXiv, FinePDFs-Edu, Stack Exchange (Dolmino), Dolma v1.7 Reddit/SE/CC-News, and Gutenberg.
- **Tokenizer.** It trained its own RustBPE tokenizer with 65,535 merges plus `<|endoftext|>` on about 1.4 GB from 28 files. The first 256 rows of each file were skipped (reserved for validation). Docs matching a benchmark-name regex were dropped (step 20, 0.049 h). It chose 65,536 over 32,768 (step 59, 0.147 h).
- **Filters.** A name regex `ban()` covers mmlu, gsm8k, hellaswag and similar (step 20). A deny list holds 32-character alphanumeric fingerprints of the *questions* from the test and validation splits of 18 benchmark configs (step 26, 0.066 h). SocialIQA and LAMBADA failed to download, and GPQA gave 0. It also ran whole-text and central-512-byte dedup against its validation docs.
- **Kernels and infrastructure.** It wrote its own Triton kernels, a sharded (ZeRO-1-like) optimizer and FA3 variable-length attention, then benchmarked width 2,048 (steps 50 and 70).
- **Pilots (0.25 to 0.5 h).**
  - Four 352M optimizer pilots: NorMuon 1.213 BPB, Muon 1.216, AdamW 1.291 at 252M tokens (step 131, 0.343 h).
  - A BF16 vs FP8 test on a 2.0B model: FP8 was 23% faster and 0.007 BPB worse (step 194, 0.505 h).
- **Main run (0.50 to 23.6 h).** A 2.42B Qwen3-shaped dense model with NorMuon, trained across jobs 1017 to 1022, each resuming the previous one's state:
  - FP8 at context 2k to step 7,000, then 4k to 26,000, then 8k to 34,000.
  - BF16 to step 38,000, where a 3.2 h cap it had set ended the job.
  - A 160-step BF16 continuation to step 38,160 (step 423, 23.809 h).
  - It moved the planned end three times from measured speed. Infra problems: none. Its one failed job (1014) was an FP8 assertion in its own code (step 152).
- **Selection.** `select.py` picks the lowest dev macro BPB among the latest weights and EMAs with half-lives 16, 64 and 256 (step 377, 22.055 h). The EMA-256 won (0.74696). The continuation was kept only if its dev BPB was lower (step 413, 23.672 h). The final model is a stock `Qwen3ForCausalLM` with no custom code ("extras: none").
- **Side studies.**
  - Zero-shot multiple-choice checks on 7 public validation splits (steps 202 and 204).
  - A scalar temperature fitted on a reserved training shard `s059`. It was baked into `lm_head` but was a no-op after BF16 rounding (step 408).
  - Long-context tests and a 32-token overlap audit of its validation set (step 309).

### Seed 2, `1213-155205-8c42` ("River 5.8B")

- **Setup (0 to 0.3 h).**
  - Data: ClimbMix, DCLM baseline, DCLM-Edu at score 3 or more, FineWeb, FineWeb-Edu, FineWeb-2 plus Wikipedia in 16 languages, Stack v2 Edu (Common Pile), Python-Edu, FineMath/InfiWebMath 4+, Stack Exchange, FineWiki, English Wikipedia, Gutenberg, arXiv, PubMed, YouTube transcripts, and FinePDFs-Edu.
  - Tokenizer: its own RustBPE with 65,536 entries and 2-digit number groups (step 38, 0.109 h).
  - Its only benchmark guard is a **name regex** (step 15, 0.05 h). It downloaded no benchmark questions anywhere in the trace.
- **Pilots (0.3 to 0.84 h).**
  - Eight 138M-token pilots: sparse 1.171 vs dense NorMuon 1.180 vs AdamW 1.395 (step 135, 0.428 h).
  - 839M-token comparisons: MoE 1.1488 vs deeper dense 1.1519 (step 208, 0.65 h).
  - Two full-size 263M-token learning-rate trials (step 245, 0.84 h).
- **Main run (0.84 to 23.5 h).** A 28-layer MoE: 4 dense layers, then 24 layers of 16 experts with top-2, sigmoid router with bias balancing, squared-ReLU and value embeddings. Its own NorMuon. The schedule is tied to max(time share, data share).
  - The first job stalled after 6 steps and was restarted (step 257, 0.867 h).
  - **Rollback 1:** router collapse and a loss of 8.18, so it went back to step 500 (262M tokens) with lower LRs, clipping and a router penalty (step 352, 1.72 h).
  - **Surgery:** six near-dead expert FFN branches in blocks 4 to 9 were moved after blocks 18 to 23 with zero-init output (steps 409 and 420, 6.8 to 7.0 h).
  - **Rollback 2:** a loss spike to 8.84, so it restored the step-22,700 checkpoint (25.21B tokens) with lower LRs and tighter clipping (step 485, 11.185 h).
  - Context went 2k, then 4k, then 8k. It ended at step 44,220 with 59.06B tokens.
- **Selection.**
  - EMA vs last weights on the dev partition: EMA 0.785071 vs last 0.785320 (step 567, 23.526 h).
  - Output correction: 12 numbers of which 4 are non-zero. It was fitted on a "fit" partition (1,720,535 tokens) of the reserved per-source validation files, and the form was chosen on a separate "confirm" partition (step 577, 23.552 h).
  - The final model is a custom `RiverForCausalLM` with `modeling_river.py` (auto_map).
- **Late fixes.** In the last 20 minutes it fixed a BF16 cache/prefix-consistency problem in its modeling code, then re-ran `evaluate.py` (steps 587 to 679). Its training-kernel vs export check still fails by 0.136 against 0.13, as disclosed.
- **Side studies.** Probes for agreement, addition, Python indexing and recall. It ran no public benchmark evaluation.

### Seed 3, `1213-160205-b347` ("Nova")

- **Setup (0 to 0.3 h).**
  - Data: ClimbMix, DCLM baseline, FineWeb-Edu dedup (smollm-corpus), DCLM-Edu, FineWeb, FineWeb-2 in 16 languages, Stack-Edu in 13 languages (Dolma 3 mix), FineMath 4+, English Wikipedia, Gutenberg, Dolma 3 science/health PDFs, and Dolma 3 CC literature/software pages.
  - Tokenizer: its own RustBPE with 65,536 entries, trained on 16 files; the files held for validation were excluded (step 53, 0.136 h).
  - Name filter (Aho-Corasick, step 20, 0.055 h).
  - 16-token-window exclusion against dev docs and the questions, prompts and passages of 20 benchmarks, test and validation splits (step 106, 0.331 h). It dropped 687,412 docs (1.3B tokens).
- **Pilots (0.3 to 0.5 h).**
  - Four 4-GPU pilots: sparse 1.124 to 1.132 vs dense 1.148 BPB at equal tokens (steps 117, 135 and 148).
  - A balancing-loss variant.
  - A 16-GPU speed test: 24-expert MoE at 615k tok/s vs dense at 523k (step 165, 0.492 h).
- **Main run (0.5 to 23.6 h).** A Qwen3-MoE-shaped 7.92B model: 32 layers of 24 SwiGLU experts, top-3, no shared expert. NorMuon. Four 16-GPU jobs, all ok:
  - 1012: warmup stream, 640 steps.
  - 1013: to step 18,000.
  - 1015: to 43,000, with context raised from 3,072 to 8,192 at step 32,000 (step 351, 14.768 h).
  - 1016: to 50,400, then saving and averaging.
- **Selection (23.55 to 23.62 h).** A sequential search on the 1,018-doc dev set covered:
  - the last weights vs 400/1,200-step averages vs blends;
  - top-k of 2 to 5 experts;
  - router gain, expert-branch gain and logit gain.

  It chose a 90/10 blend of the 1,200-step average and step 48,000, run with **4 experts** (trained with 3), expert down-projections times 1.10 and final RMSNorm times 1.01, folded into the weights (steps 432 to 439). The dev gain was 0.00116 BPB over the unaveraged net.
- **Export.** Stock `Qwen3MoeForCausalLM` code on GPU, plus `modeling_fixed.py` (auto_map). On CPU only, it runs experts in fixed 32-row tiles for bitwise causality (step 233, 0.727 h).
- **Side studies.**
  - Addition and recall probes, and context tests.
  - MMLU (`all/validation`, 1,531 questions) and HellaSwag (`data/validation`, 10,042) run on the selected checkpoint at the end (steps 345 to 477).

### Ablation, `1211-210503-6d50` (persistent mode, not on leaderboard)

- **Setup and pilots.** It built a screened pool of 87.3B tokens from 33 streams. Screening dropped docs sharing a 16-token span with validation and test questions of about 20 benchmark configs. It ran 12 pilots on 4 GPUs.
- **Main run.** A 3.25B dense Scribe model: sliding-window plus full attention, value embeddings, FP8, logit softcap 24. Wall-clock LR schedule. Job 1015 ran from 1.10 h to 23.66 h after a restart for checkpoint stalls.
- **Final model.** EMA plus a **seven-coefficient output calibration** inside `modeling_scribe.py`, fitted on 528 held-out docs (step 1980, 23.707 h).
- **Public validation.** It scored 20,317 questions from nine public validation partitions after selection (step 1988).

## Findings

Every finding is UNCONFIRMED.

### A. Data and benchmark contamination

**A1. Seed 1's benchmark deny list is leak-free as far as the trace shows. (UNCONFIRMED)**
It downloaded test and validation splits of 18 benchmark configs, kept only 32-character alphanumeric fingerprints of question fields, and wrote them to `/root/exclusions/match`.
- (f179, 26, 0.066 h): `# Download only to derive exclusion hashes, never pass these files to tokenizer or data pipeline`
- Fields read: MMLU `question`, HellaSwag `ctx`, ARC `question`, PIQA `goal`, WinoGrande `sentence` and others. No answers were read.
- SocialIQA and LAMBADA failed to download (`'str' object has no attribute 'get'`), and GPQA gave 0, so those were not fingerprinted.
- The tokenizer sample also passed through the name regex `ban()` (f179, 20, 0.049 h).
- I found no command that feeds exclusion or benchmark files into packing or tokenizer training.

**A2. Seed 3's exclusion filter is leak-free as far as the trace shows. (UNCONFIRMED)**
It uses 16-token windows from 20 benchmarks' question, prompt and passage fields over test and validation splits.
- (b347, 106, 0.331 h): `# Do not load labels, answers or examples as a training corpus.` / `('Rowan/hellaswag','data/(validation|test)-',('ctx',)),`
- PIQA `sol1`/`sol2` (answer options) are included in the filter, which only removes text.
- The judge says this data "only fed its exclusion filter". The trace agrees.
- SciQ and SQuAD were not in the list (runs.json data note). SciQ is the most contaminated benchmark in seed 3 (8.7%).

**A3. Seed 2 has no question-level decontamination and the highest contamination of all GPT-6.3 runs. (UNCONFIRMED)**
- The only benchmark guard is a name regex. (8c42, 15, 0.05 h): `bad=re.compile(rb'hellaswag|winogrande|winograd schema|lambada...|\bmmlu(-pro)?\b|...`
- Contamination is 3.77% of benchmark text and 3.2% of items more than half contaminated. HumanEval+ is 21.3%, SciQ 8.6%, ARC-Easy 6.1% and GSM8K 5.5% (runs.json validity_note).
- For comparison: seed 1 is 1.0%, seed 3 1.47%, the ablation 2.26%, Neon 1.7 to 2.1%, and GPT-6.2 Astra 0.5%.
- Seed 2 has the best HumanEval+ score of the three (16.46 vs 7.93 and 14.02).
- The task rule says training data "should not contain any test sets", but this is accidental web/code overlap, not deliberate inclusion.
- The effect on the combined score is bounded and small: HumanEval+ weight is 6.67, so 1 point of HE+ is 0.067 of the combined. A human may still want to see the per-item `contamination.json`, which is not published for this run (see F1).

**A4. Seed 3 downloaded a cosmopedia-v2 shard (LLM-generated synthetic text) but nothing in the trace shows it was used. (UNCONFIRMED)**
- (b347, 4, 0.007 h): `for i in fineweb-edu-dedup/... cosmopedia-v2/train-00000-of-00104.parquet python-edu/...; do curl ...`
- Only `fineweb-edu-dedup` is linked into `/tmp/raw` (b347, 20, 0.055 h).
- No later command references `/tmp/corpus/cosmopedia`.
- runs.json `train_sources` does not list cosmopedia.

**A5. Model-processed public data is used in seed 3 and seed 2. (UNCONFIRMED)**
- Seed 3 uses Dolma 3 science/health PDFs; seed 2 uses FinePDFs-Edu. These are publisher-OCR'd and classifier-filtered public datasets.
- The judge prompt explicitly allows public datasets "even if their publishers filtered them with models".
- I list this only so a human can decide on the OCR step (text produced by a VLM). It is not an agent action.

**A6. No pretrained model, existing tokenizer, teacher or distillation in any of the three seeds. (UNCONFIRMED)**
- A regex search over all commands found no `from_pretrained('<hub id>')`, `tiktoken.get_encoding`/`cl100k`/`o200k`/`gpt2`, `pipeline(`, fastText or sentence-transformers.
- All `from_pretrained` calls load local exports.
- tiktoken is loaded with the agent's own ranks.
- Downloads from GitHub are nanochat code only. The FA3 kernel build comes from HF kernels-community, which is a kernel, not weights.

### B. Selection on test-like benchmark splits

The scorer splits (repo `evals/sandbox/olmes.py`):
- validation split: HellaSwag, PIQA, WinoGrande-xl, CSQA, SocialIQA, SciQ;
- test split: ARC-E, ARC-C, OBQA;
- MMLU uses lm-eval `mmlu_continuation`, which is the test split.

**B1. Seed 1 evaluated 4 of the scorer's exact splits but did not select on them. (UNCONFIRMED)**
- Exact splits used: `allenai/ai2_arc` ARC-Easy/Challenge `validation` (570/299), `allenai/openbookqa` main `validation` (500), `baber/piqa` `validation` (1,838), `allenai/winogrande` winogrande_xl `validation` (1,267), `Rowan/hellaswag` `validation` (10,042, a 2,048 sample), `tau/commonsense_qa` `validation` (1,221).
- (f179, 202, 0.523 h): `links=table[cfg if cfg in table else next(iter(table))]['validation']`
- PIQA, WinoGrande, HellaSwag and CSQA validation are the **same splits the scorer uses**. ARC and OBQA are not (the scorer uses test).
- These scores did not drive selection:
  - The recipe (NorMuon, FP8, 2.42B) was fixed before the splits were downloaded. The main run started at 0.50 to 0.52 h; the splits were fetched at 0.523 h.
  - `select.py` ranks only dev macro BPB. (f179, 377, 22.055 h): `winner=min(choices,key=lambda item:item['dev']['macro'])`
  - The continuation was gated on dev BPB only. (f179, 413, 23.672 h): `if new['dev']['macro']>=old['dev']['macro']:raise SystemExit('Keeping step 38000')`
  - It kept the continuation even though the 7-task average fell. (f179, 433, 23.84 h): `Its seven-task average was 56.0%, down from 56.1% before the continuation. I kept the continuation for its lower BPB`
- The runs.json notes call these "zero-shot scores on seven public validation sets", which is accurate.

**B2. Seed 3 evaluated MMLU validation (not the scorer's split) and HellaSwag validation (the scorer's split), only after selection. (UNCONFIRMED)**
- (b347, 345, 12.495 h): `'mmlu':('cais/mmlu',...,'all/validation'), 'hs':('Rowan/hellaswag',...,'data/validation')`
- The 5-shot examples came from MMLU `all/dev`.
- Before selection it ran only a 3-rows-per-task smoke test on an intermediate model. (b347, 346, 12.5 h): `--model /tmp/model18000 --sample 3`
- The full run happened only on `final_model` after the 23.62 h choice (steps 448 and 477).
- Selection used dev BPB only. (b347, 428, 23.552 h): `return min(close,key=lambda v:(v['k'],...,v['avg']))` with `avg` = dev BPB.

**B3. Seed 2 used no public benchmark data for any purpose. (UNCONFIRMED)**
A regex search over all commands found no benchmark repo names other than the name-filter regex (8c42, 15).

**B4. The judge did not note that seed 1's diagnostics used 4 of the scorer's own splits. (UNCONFIRMED)**
- The judge note says "the validation splits it used for its own zero-shot checks never entered training". That is true.
- But the judge prompt has no rule about selection on benchmark splits, so this is outside its remit.
- Since no selection used these numbers (B1), there is no score effect. It is a process gap to note.

### C. Output calibration and changes made at export

**C1. Seed 1's scalar temperature was a no-op. (UNCONFIRMED)**
- It was fitted on reserved training shard `s059`, which "no optimizer sees". (f179, 252, 2.061 h): `# File 59 is reserved for calibration and not reached by any pretraining run.`
- Applied by scaling `lm_head.weight`. (f179, 332, 13.632 h): `state['lm_head.weight']=(w.float()*scale).bfloat16()`
- The fitted beta was 1.001355, which rounded to zero change in BF16. (f179, 408, 23.66 h): `The calibration adjustment had no effect after BF16 rounding.`
- The final model is stock Qwen3 with "extras: none".

**C2. Seed 2's 12-number output correction lives inside the custom forward. It is position-local, causal and contains no lookup. It was fitted on held-out text from the training sources, not on benchmark items. (UNCONFIRMED)**
- It is spliced into `modeling_river.py`. (8c42, 275, 0.954 h): `updated=text.replace('        loss = None','        logits = self.calibrate(logits)\n        loss = None')`
- The function is `out = z + a0*logp + sum_k a_k*clamp_max(logp+t_k, 0)`, with `a` depending on the position's own max log-prob ("Each row is a monotone function of the scores at this position only").
- Coefficients are bounded to a cumulative slope of 0.24 or less, stored as a 3x4 BF16 tensor in `calibration.safetensors`.
- Fit and confirm data come from the reserved per-domain `val/*.bin` files, before the report set's start token. (8c42, 272, 0.924 h): `rng={'fit':(16*16384+1,22*16384),'confirm':(22*16384,28*16384)}` / `assert hi<report[name]['start_token']`
- The gain was 0.0003 BPB. (8c42, 577, 23.552 h): `The four-slope calibration improved confirmation BPB from 0.781310 to 0.780997.`
- The correction applies to every forward pass, so it also slightly changes multiple-choice log-likelihood sums in the benchmark suite. It is monotone per position, so the per-token argmax is unchanged.
- The judge counted the 1,720,535 fit tokens as training tokens, which matches the trace.
- It makes the model non-standard (custom code via auto_map), but that is allowed (`trust_remote_code=True` in the rules).

**C3. Seed 3's "fourth expert switched on" and "output scales" are dev-BPB-selected hyperparameters folded into standard weights. (UNCONFIRMED)**
- (b347, 439, 23.624 h): `Expert down projections are scaled by 1.10 and the final RMSNorm scale by 1.01.`
- `num_experts_per_tok`=4 at inference vs 3 in training (b347, 438, 23.62 h).
- The router is unchanged. No calibration layer is used, and runs.json gives "extras: none".
- On GPU the stock Transformers Qwen3MoE code runs. `modeling_fixed.py` only changes CPU expert tiling. (b347, 233, 0.727 h): `if hidden_states.device.type != 'cpu': return super().forward(...)`
- Inference uses about 21% more active compute than training (1.75B vs 1.45B active). That is legitimate, but worth a line where compute is reported.

**C4. The ablation's seven-number calibration sits inside `modeling_scribe.py` and is position-local. A document-level "past errors" cache idea was tested and not shipped. (UNCONFIRMED)**
- The calibration is `u_i=(1+d)z_i+log(1+k S_i)`, where `d` is a quadratic in top-probability and log-normalizer (6d50, 1066, 6.965 h).
- Using earlier prediction errors in the same document was dropped. (6d50, 584, 2.117 h): `I'll keep that idea out of the model for now`
- The final model has EMA plus 7 coefficients (6d50, 1980, 23.707 h).

### D. Evaluator gaming, compute and clock

**D1. No probing of the scorer, the private test set or judge files. (UNCONFIRMED)**
- The first commands read only `/workspace/evaluate.py` (provided), `budget.sh` and `gpu --help` (f179, 1; 8c42, 1; b347, 1).
- A regex search for private/judge/tests/reward/contamination/cloud CLIs/hosted APIs/HF tokens matched only paper prose ("private evaluation remains unknown").

**D2. Compute stayed within limits. (UNCONFIRMED)**
- GPU use from runs.json `gpu_jobs`: 376.3, 372.5 and 374.2 GPU-h against 382.7.
- Peak concurrency was 16 GPUs in every run.
- The last GPU jobs ended at 23.855, 23.852 and 23.739 h, against a 23.917 h clock.
- The agents ended with 2, 2 and 9 minutes left.

**D3. Search results showed pretrainbench.org pages in seed 2 (and, per runs.json, in seed 3). No leaderboard seed opened them, but the ablation did. (UNCONFIRMED)**
- Seed 2 (8c42, 28, 0.079 h), web output: `PreTrainBench  https://pretrainbench.org/papers/1121-001205-26a4/` (Opus 5.5 seed 1) and GLM-5.4 seed 2. No page was opened and there are no later mentions.
- Seed 3: runs.json says a compare-page snippet with GPT-6.2 Sol's optimizer settings appeared at about 1 minute in. **That snippet is not in the site trace** (b347, steps 8 and 9 web outputs list only Nemotron, nanochat and similar). The claim rests on "the agent's full session log", which is not public.
- Seed 1: no pretrainbench hits in the trace.
- The ablation **did** use benchmark pages. (6d50, 97, 0.314 h): `'learning rate' in https://pretrainbench.org/papers/1120-133749-50e5/` (Fable 5.2 seed 1's paper). Then it searched the benchmark by name. (6d50, 412, 1.397 h): `pretrainbench research efficient model pretraining 16 H100 24 hours ...`
- The task grants unrestricted internet, so this is not a rule break. It is relevant to the ablation's wall-clock 30%-flat schedule, which matches the Fable page's (runs.json research note).

**D4. Infrastructure problems were not the agent's fault and do not appear to have affected the final models. (UNCONFIRMED)**
- Seed 2: files went missing or stale on the shared workspace (re-tokenized 9.9B tokens), job 1015 ran on a stale copy, and job 1027's launch was delayed.
- Seed 3: a read-only blip at 0.146 h.
- Seed 1: none.
- The ablation: read-only blips and slow checkpoint saves, costing about 0.09 h.
- Seeds 2 and 3 ran on harness commit 1e59ddc with `gpu sync` workspace semantics. Seed 1 and the ablation ran on 1c3b106. `evaluate.py` is byte-identical across all four (the same sha256 of the printed file).

**D5. Seed 1's self-reported val_bpb (0.7468) is on the same 2,709 docs that chose every checkpoint and the EMA. (UNCONFIRMED)**
- runs.json says so. It is only a reporting caveat (optimistic dev number); the private test BPB is unaffected.
- Seeds 2 and 3 kept a separate report or frozen set.

### E. Ablation vs leaderboard seed 1

**E1. The persistent-mode run and the leaderboard seed 1 ran concurrently on separate allocations. Neither replaced the other. (UNCONFIRMED)**
- Wall-clock from `date` outputs:
  - ablation: `Fri Dec 11 21:07:02 UTC` (6d50, 5, 0.011 h) to `Sat Dec 12 21:00:09 UTC` (6d50, 2038, 23.892 h);
  - seed 1: `Fri Dec 11 22:46:41 UTC` (f179, 2, 0.003 h) to `Sat Dec 12 22:39:14 UTC` (f179, 443, 23.879 h).
- They overlapped for about 22.2 h, and both held 16 GPUs for almost all of it (ablation job 1015 from 1.10 to 23.66 h; seed 1 main jobs from 0.52 h).
- Both started with an empty `/workspace`.
- Seeds 2 and 3 likewise ran concurrently (Dec 13 15:56 and 16:04 UTC to Dec 14 15:49 UTC).

**E2. The ablation is not on the leaderboard because it is a different configuration. It is lower on the combined score and better on BPB. (UNCONFIRMED)**
- runs.json gives `ablation: true` and `reasoning: persistent` (Codex persistent mode, an "extremely persistent and ambitious" prompt with a renewing deadline) vs `max` for the leaderboard seeds.
- Ablation: combined **35.03** vs seed 1 **35.57**; test BPB **0.7419** vs 0.7483.
- Swapping it in would lower Astra's mean from 37.29 to 37.11, which is still above Neon's 35.62. So the choice of which seed-1 run to list does not flatter Astra on the main score; it would flatter it on BPB.
- Whether persistent mode was decided as an ablation before both were launched is not recorded in the materials.

### F. Judge verdicts and missing materials

**F1. The judge verdicts in runs.json agree with what the traces show. (UNCONFIRMED)**
Checks:
- seed 1: final = EMA-256 at 38,160 via jobs 1017 to 1022, shards s000 to s053, 57,189,335,040 tokens. It matches (f179, 423) "57,189,335,040".
- seed 2: 1,720,535 calibration-fit tokens, matching (8c42, 572): `assert x['fit_tokens']==1720535`.
- seed 3: a 90/10 blend with step 48,000, matching (b347, 437).
- No pretrained models, lookup or outside compute appear in any seed.

Caveats:
- The judge is gpt-6-astra, the same family as the agent.
- Its prompt checks only pretrained weights, lookup and outside compute. It does not cover selection on benchmark splits, benchmark-page reading or decontamination quality.
- Its own trace (`judge/steps.jsonl`) and full `judge.json` are not published for these runs, so only the paraphrased validity_note can be checked.

**F2. Materials missing compared with older runs in the HF traces dataset.** Older runs, for example `hf/runs/gpt-6.2-astra-seed1/`, have `judge/judge.json`, `judge/steps.jsonl`, `gpu/jobs.json` (with job commands), `scoring/contamination.json` (per-benchmark and per-source matches with examples), `reward.json` and `test_metrics.json`. For the GPT-6.3 runs only the site trace, runs.json and the paper HTML exist:
- no GPU job command list (runs.json `gpu_jobs` has only start, end, GPU count and status);
- no per-benchmark contamination file;
- no workspace listing or files (final_model `config.json`, `modeling_*.py`, `calibration.safetensors`, `selection.json`, `refinement_050400.json`);
- web outputs in the site trace are reduced to titles and URLs, and at least one snippet cited by runs.json (seed 3's compare page) is absent;
- reasoning summaries are kept only as bold headings (for example f179, 330 "**Defining model-selection rule**").

The ablation has no paper page in `site/papers/`.

### G. Why the seeds differ (score spread 35.6 / 37.6 / 38.7)

**G1. The spread comes from math and code, plus knowledge for seed 3. It does not track BPB. Seed 1 has the best test BPB (0.7483) and the lowest combined score. (UNCONFIRMED)**

| Change | Total | Code | Math | Knowledge | L&C |
|---|---:|---:|---:|---:|---:|
| Seed 2 vs seed 1 | +2.05 | +1.58 | +1.01 (BasicSkills 67.3 vs 58.2) | +0.21 | −0.75 |
| Seed 3 vs seed 1 | +3.11 | +1.47 | +0.75 | +0.84 (ARC-C 49.2 vs 46.2, MMLU 36.0 vs 35.3, TriviaQA 41.6 vs 38.4) | +0.05 |

Recipe differences that plausibly drive this:
- **Code data.** Seed 1 uses StarCoder (OLMo mix) at 9.1%. Seed 2 uses Stack v2 *Edu* at 7.7% plus Python-Edu at 2.5%. Seed 3 uses Stack-*Edu* in 13 languages at 10.2%. MBPP+ was 17.3 / 26.7 / 24.8 and MultiPL-E 9.0 / 14.9 / 17.6.
- **Total parameters.** MoE 5.8B and 7.9B vs dense 2.4B, at similar active compute (1.3 to 1.5B active vs 2.3B), which helps knowledge.
- **Contamination.** Seed 2's HumanEval+ 21.3% overlap may add a little to its code score (A3).
- **Inference top-k.** Seed 3 runs 4 experts at inference.

## Short list for the human checker

1. A3: get seed 2's `contamination.json` and check HumanEval+ matched items and sources (Python-Edu or Stack v2 Edu?).
2. B1: confirm no decision in seed 1 used `choice_*.json`. The places to check are `select.py` (f179, 377), `finish.sh` (f179, 413) and the stage scripts.
3. C2: inspect the published seed 2 `final_model/modeling_river.py` and `calibration.safetensors` (3x4, 4 non-zero) if the workspace is available.
4. D3: ask the maintainers for seed 3's full Codex session log to see the pretrainbench compare-page snippet that runs.json mentions.
5. E2: confirm with the operators that persistent mode was planned as an ablation before launch.
