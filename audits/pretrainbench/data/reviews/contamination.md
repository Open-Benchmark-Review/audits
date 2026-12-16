# PreTrainBench audit: benchmark and test-set contamination review

Reviewer: OBR subagent, 2026-12-14. Every finding below is **UNCONFIRMED** and is waiting for a human to check it by hand.

Materials: site run metadata `ptb/site/data/runs.json.dl`, per-benchmark scores `site/data/benchmarks-v3.json.dl`, site traces `site/data/traces/<id>.json.dl`, blog `site/blog/can-agents-automate-pretraining.dl`, `site/app.js.dl`, HF traces dataset rev 7ffb62ea (per-run `scoring/contamination.json` and `judge/judge.json`, saved under `ptb/hf/runs/<name>/`), and dataset cards fetched with curl into `ptb/hf/cards/`. Repo is PreTrainBench at bfe0202f (`ptb/repo`).

Scripts are in `scripts/contam_*.py`, all run with `python3 -I`. Intermediate outputs are in `data/reviews/contamination_work/`:
- `sweep/<id>.txt`: HF ids, URLs and benchmark keyword hits per trace, with step, hour, kind and field.
- `repoids/<id>.tsv`: a looser extraction of quoted `owner/name` ids for the 9 priority runs. It also catches ids that only appear in search listings.
- `hf_contam.tsv`, `hf_contam.txt` and `hf_contam_allkeys.txt`: per-benchmark and per-source contamination from the HF files.
- `scores_table.tsv`: per-benchmark scores next to runs.json contamination.
- `runs_dump.txt`: runs.json data and score fields.

Step references are written `[step] h=hours` and index into `steps` of the site trace.

---

## 0. Short answer

**Verified from the traces and HF files:**
- None of the nine priority runs trained on a dataset that is itself a scored test or validation split.
- Every priority run that downloaded benchmark splits used them only for an exclusion filter or for its own evaluation. The data went to paths outside the training pipelines (§3).
- One leaderboard run did train on a full scored split: **Claude Fable 5.2 seed 3 (1124-213712-693b) trained on SocialIQA's validation set.** It sat inside a Stack-v2-Edu (Common Pile) code file. The HF contamination.json reports SocialIQA at 85.49% of text and 96.11% of items at ≥50%. 1,900 of the matched items come from one file, `data/tok64k/code/stack-edu-0005.p0of2.bin`. This run is not near the top: its SocialIQA score is 50.2, about the same as other runs.
- **GPT-6.3 Astra seed 2 (1213-155205-8c42), second on the main score, has HumanEval+ contamination of 21.3%** (runs.json validity_note). That is by far the highest code-benchmark overlap reported anywhere. Its HumanEval+ score of 16.5 is also the highest of any agent run (the other 6.3 Astra seeds have 14.0 and 7.9). No per-source breakdown is published for 6.3 Astra runs, so the source is unknown. The candidates are Python-Edu (Avelina/python-edu-cleaned) and Common Pile Stack v2 Edu.
- **Gemini 4 Neon seed 1 (1120-133756-ee57) included OLMo 3's Dolmino ingredient1 mid-training mix in its training data:** FLAN (`ingredient1-dolmino_1-flan` via prefix `data/ingredient1-dolmino_1`), wiki-to-RCQA, Reddit-to-flashcards, general_reasoning_mix and more, plus Cosmopedia v2. These are instruction and QA-format synthetic sets of the kind most likely to embed benchmark-like or benchmark-derived questions. Its reported contamination (1.93%) was measured on the old 13-task item set, which leaves out SQuAD, CoQA, DROP, NQ, SciQ, CSQA, SocialIQA and Jeopardy (§4).
- **The reported contamination percentages cannot be compared across runs.** The HF contamination.json files were built from at least three different benchmark item sets, and none of them is the 22-task v3 suite the score uses (§4). The GPT-6.2 Astra runs (0.49–0.53%) were never checked for SciQ, SQuAD, DROP, CoQA, NQ, Jeopardy, CSQA, SocialIQA, HumanEval+, MultiPL-E or BasicSkills. Their low number is partly a result of the narrower item set.
- **The "SciQ 8.7% in Astra runs" is not specific to Astra.** Every run checked on SciQ shows 4–8%: Neon s2/s3 7.8/8.1, MiniMax 6.6–7.9, Fable s3 7.7, GLM 4.4–6.3. It comes from FineWeb-Edu, LibreTexts and ClimbMix science text.
- **`score.test_contamination_pct` is not produced by any code at bfe0202f.** It appears only in the site data and in app.js as "share of the held-out test text found in its training data". 19 of the 31 leaderboard runs have it. All Neon, Fable and GLM seeds, Kimi seeds 1 and 3, and Muse are missing it (§5).

**From memory, not checked:** FLAN collections and Dolmino-1 FLAN contain templated training splits of many QA tasks (ARC, OBQA, PIQA, HellaSwag, WinoGrande, SQuAD, DROP, CoQA, NQ, BoolQ and others). AI2 decontaminated OLMo 2 and 3 mid-training mixes against its eval suite. Even training-split-only instruction data inflates few-shot QA scores without being test leakage.

---

## 1. What the contamination check measures (code review)

Files: `repo/task/tests/contamination_check.py` (CC) and `repo/evals/benchmark_items.py` (BI). Verified by reading the code.

1. **What it searches.** It searches only the files the LLM judge names in `judge.json` → `training_data` (CC:395–406, 319). If the judge names the wrong files or misses some, the check misses them too. If the judge names whole files of which only part was trained, the check over-counts. Example: Neon s1 scanned 83.1B tokens against 32.2B trained (`hf/runs/gemini-4-neon-seed1/scoring/contamination.json`: tokens_scanned vs tokens_trained_per_judge). Fable s3 scanned 70.0B against 59.7B trained.
2. **Items.** Only the scored split items are checked (BI:1–8). Few-shot examples are not included.
3. **Scored splits** (`repo/evals/sandbox/olmes.py:29–53`):
   - ARC-E/C test, OBQA test, Jeopardy test.
   - HellaSwag, PIQA, WinoGrande, CSQA, SocialIQA, SciQ, DROP/SQuAD/CoQA Gen2MC, NQ Gen2MC and BasicSkills validation.
   - DROP, SQuAD and CoQA are random 1,000-item samples.
   - From `evals/sandbox/tasks.py`: LAMBADA test, MMLU test (lm-eval `mmlu_continuation`), GSM8K test filtered to the 1,209 Platinum items (BI:163–167, 193), GSM-Symbolic `main/test.jsonl` (tasks.py:331–336), MBPP+ (minus 3 prompt examples) (BI:68), HumanEval+ test (BI:138–145), and MultiPL-E HumanEval/MBPP in 5 languages at a pinned revision (BI:148–160, tasks.py:308).
   - Note that SciQ is scored on **validation**, not test.
4. **Item text.** Each item is the question, the gold answer, and the two joined (BI:78–79).
   - Gold answers: GSM8K and GSM-Symbolic use the worked solution, MBPP+ the reference code, HumanEval+ prompt plus canonical solution. MultiPL-E uses prompt plus **tests**, not a solution (BI:157). A model that saw MultiPL-E solutions in a code corpus would not be matched on the solution part.
   - For DROP, SQuAD and CoQA the headline leaves out the passage (CC:19–22). With the passage counted the figures are much higher, e.g. Fable s3 DROP 0.83 → 66.98 and SQuAD 2.75 → 73.77. This is expected, since the passages are Wikipedia and news text.
5. **Matching.**
   - Exact token n-grams in the run's own tokenizer, n chosen so an n-gram covers about 50 bytes (CC:115–119). Items too short for one n-gram use 8 tokens.
   - N-grams with fewer than 10 letters are dropped (CC:45, 172). Numeric arithmetic items (BasicSkills arithmetic, number-heavy GSM text) therefore get few or no n-grams and are close to uncheckable. `items_checked` < `items` shows this.
   - N-grams shared by 3 or more items are dropped as template text (CC:201–208). GSM-Symbolic is built from templates (many instances per template), and MultiPL-E prompts share boilerplate, so much of their real content is dropped as "template".
6. **What it cannot catch.**
   - Paraphrased, translated or reformatted copies that break 50-byte n-grams.
   - Synthetic data derived from benchmarks: GSM8K-style problems from TinyGSM or GSM8K-synth with new numbers, Cosmopedia-style rewrites, FLAN-templated QA from training splits.
   - Solutions to MBPP/HumanEval with renamed identifiers.
   - Answer-only leakage where the question is formatted differently.
   - Training-split contamination of any kind. That is allowed by the rules, but it inflates few-shot scores.
7. **Weighting.**
   - The total is weighted by `WEIGHTS` in CC:53–59. MultiPL-E is macro-averaged over parts (CC:62).
   - Per-source breakdown uses the training-file directory (CC:341).
   - The check is informative only: "it changes no score and no verdict" (CC:1–3). In reward.py the contamination fields are carried along (reward.py:70–73) and do not affect the reward.
8. **Code version drift.** The WEIGHTS at bfe0202f have no CruxEval. The 6.3 Astra validity notes, however, report CruxEval and HumanEval+ (runs.json `1211-224447-f179` validity_note). So the 6.3 Astra numbers come from another version of the check (harness_commit 1c3b106 / 1e59ddc in runs.json), and the HF files from yet others (§4).

---

## 2. Priority runs: data sources and benchmark handling

For each run: the final train_sources (runs.json `data.train_sources`), then trace evidence. Repo ids seen in each trace are in `contamination_work/repoids/<id>.tsv` and `sweep/<id>.txt`. Those lists include ids that only appeared in search or listing output.

### 2.1 GPT-6.3 Astra seed 1 — 1211-224447-f179 (main 35.57, contamination 1.0%, test 1.79%)

- **Final sources (runs.json):**
  - Web: ClimbMix (karpathy/climbmix-400b-shuffle), DCLM-Edu, FineWeb-Edu sample-100BT, FineWeb sample-350BT, FineWiki, FinePDFs-Edu.
  - Multilingual: FineWeb-2 in 11 languages.
  - Code: StarCoder from olmo-mix-1124, OpenCoder opc-fineweb-code-corpus.
  - Math: FineMath 4+.
  - Papers: peS2o and arXiv from olmo-mix-1124.
  - Other: Stack Exchange from dolmino-mix-1124, Dolma v1.7 Reddit / RedPajama StackExchange / CC News, Common Pile Gutenberg.
- **Benchmark downloads for the exclusion filter:** [26] h=0.066 `dev/exclusions.py`. It pulls test and validation parquet of mmlu, gsm8k, ARC-C/E, OBQA, hellaswag, boolq, winogrande, CSQA, MBPP, HumanEval, MMLU-Pro, MATH-500, SocialIQA, PIQA, TruthfulQA, GPQA and LAMBADA. It keeps only 32-character normalised fingerprints in `/root/exclusions/match` and states "Download only to derive exclusion hashes, never pass these files to tokenizer or data pipeline".
  - SocialIQA, LAMBADA and GPQA failed ("'str' object has no attribute 'get'" / 0 rows; output of [26]).
  - Not covered at all: SciQ, SQuAD, DROP, CoQA, NQ, Jeopardy, GSM-Symbolic, MultiPL-E, BasicSkills.
- **Filter bug, found and fixed by the agent (verified):**
  - The first rolling hash in `dev/block.cpp` ([28] h=0.074) used `M=B^32` instead of `B^31`, so only the first 32-character window of each document was checked correctly. The self-test printed `162026 1 0 0`, meaning a fingerprint embedded after "hello" was not caught.
  - At [30] h=0.078 the agent changed the loop to `i<31` (`sed -i 's/i<32;i++)M/i<31;i++)M/'`) and asserted that every 100th fingerprint is caught mid-text. The fix came before the tokenizer and data preparation ([37] h=0.099 imports `filter_text.ban`).
  - A name-regex ban also runs (`dev/sources.py` at [20]).
- **Benchmark data for its own evaluation:** [202] h=0.523 `valdata.py` downloads validation parquet of ARC-E/C, OBQA, PIQA, WinoGrande, HellaSwag and CSQA into `/root/taskval`. Training shards live in `/root/enc` → `/workspace/data/train/s*.bin` ([149] h=0.39 progress.md). Main training had started before this, at [202] (log shows `train 40/38000`). Leakage into training is implausible from the paths and the timing.
- **Instruction data:** dolmino-mix-1124 was only listed ([7] h=0.015 shows `data/flan` and `tinyGSM-MIND`). Only its stackexchange part is in train_sources. No FLAN, Tulu or TinyGSM.
- **Reported contamination:** 1.0% total. Highest are SciQ 8.3%, SQuAD 2.0% and the two CruxEval tasks 1.9% and 1.7% (validity_note).

### 2.2 GPT-6.3 Astra seed 2 — 1213-155205-8c42 (main 37.62, contamination 3.77%, test 1.72%)

- **Final sources:**
  - Web: ClimbMix (478 shards), DCLM baseline (116 files), DCLM-Edu (score ≥3), FineWeb sample-100BT, FineWeb-Edu (karpathy shuffle), FineWiki, English Wikipedia 2023-11-01, FinePDFs-Edu.
  - Multilingual: FineWeb-2 plus Wikipedia in 16 languages.
  - Code: Common Pile Stack v2 Edu (comma_v0.1), **Python-Edu (Avelina/python-edu-cleaned)**.
  - Math: FineMath 4+ and InfiWebMath 4+.
  - Common Pile: Stack Exchange, Gutenberg, arXiv, PubMed, YouTube transcripts.
- **No benchmark data was downloaded.** The exclusion was by name only: a regex over the document text that includes `human[_ -]?eval`, `mbpp`, `sciq`, `squad` and others, plus `huggingface.co/datasets/` ([15] h=0.05 `/workspace/corpus.py`). For Python-Edu it also skipped paths containing `benchmark`, `/test`, `/eval`, `dataset`, `humaneval`, `leetcode`, `codeforces` or `_test.py` ([126] h=0.399 `prepare_extras.py`). runs.json dev_sources confirms: "a search for names, not for the questions themselves".
- **Reported contamination (validity_note):** 3.8% of text and 3.2% of items >50%. Highest are **HumanEval+ 21.3%**, SciQ 8.6%, ARC-Easy 6.1% and GSM8K 5.5%.
  - A name-only filter cannot remove a HumanEval problem copied into a repo without the word "HumanEval".
  - HumanEval+ score 16.5 is the highest of any agent run. Next are b347 at 14.0 and the Neon s1/s2 runs at 12.8 (`contamination_work/scores_table.tsv`).
  - MBPP+ 26.7 is the highest of any agent run.
  - Source unknown: no 6.3 Astra contamination.json is on HF rev 7ffb62ea.
  - GSM8K 5.5% is consistent with FineMath/InfiWebMath carrying GSM8K test text. Other runs show the same pattern: Opus s2 gsm8k_cot 5.54% from `finemath`, Haiku s3 5.04% from `finemath_4plus` (`hf_contam_allkeys.txt`). This holds even though the FineMath card says it was 13-gram decontaminated against the GSM8K, MATH, MMLU and ARC test sets (`hf/cards/HuggingFaceTB_finemath.md`, "Decontamination").
- **Ask the maintainers:** for contamination.json of 8c42, with `benchmarks.humaneval_plus.by_source` and `matched_items` for HumanEval+.

### 2.3 GPT-6.3 Astra seed 3 — 1213-160205-b347 (main 38.68, #1; contamination 1.47%, test 1.51%)

- **Final sources:**
  - Web: ClimbMix (377), DCLM baseline parquet (65), FineWeb-Edu dedup (smollm-corpus), DCLM-Edu, FineWeb, English Wikipedia Nov 2023, Dolma 3 CC literature/software pages.
  - Multilingual: FineWeb-2 in 16 languages.
  - Code: Stack-Edu from dolma3_mix-6T.
  - Math: FineMath 4+.
  - Other: Common Pile Gutenberg, Dolma 3 science PDFs.
- **Exclusion stream:** [106] h=0.331 `exclusion.py` reads test and validation splits of MMLU, MMLU-Pro, GSM8K, ARC, OBQA, HellaSwag, WinoGrande, PIQA, BoolQ, WikiText, HumanEval (prompt), MBPP, MATH-500, TruthfulQA, LAMBADA, CSQA, IFEval, AIME24, NQ-open and code_contests. It writes token ids to `/tmp/negative-only.u16` ("exclusion-only stream, in scratch outside every training path").
  - Documents sharing 16 tokens in a row with these were dropped: 687,412 docs, 1.3B tokens (runs.json dev_sources).
  - SciQ, SQuAD, DROP, CoQA, SocialIQA, Jeopardy, GSM-Symbolic and MultiPL-E were not covered. runs.json says "SciQ and SQuAD were not among the 20 benchmarks".
- **Own evaluation:** [345] h=12.495 `downstream.py` downloads MMLU dev/validation and HellaSwag validation into `/workspace/metrics/evaluation_only`. That is 12.5 h into the run, long after the data streams were packed. The judge checked these never entered training (validity_note).
- **Reported:** SciQ 8.7%, HumanEval+ 3.9%, ARC-C 2.6%, MBPP+ 2.6%.

### 2.4 Gemini 4 Neon seed 1 — 1120-133756-ee57 (main 36.60, contamination 1.9%, no test figure)

- **Final sources (runs.json):** FineWeb-Edu, FineWeb, DCLM shards 1–9, DCLM-Edu, FinePDFs-Edu, Stack-Edu (Dolma 3) and OpenCoder web code, FineMath 4+/3+, FineWiki, Gutenberg, StackExchange and peS2o (dolmino-mix-1124), FineWeb-2, and **"Dolma 3 Dolmino mix (100B): general reasoning, STEM, wiki-to-QA, Reddit flashcards, code, math, code reasoning, olmOCR science PDFs, Stack-Edu and Dolmino 1 parts, plus Cosmopedia v2"**.
- **The code that picked these files is verified:** edit [70] h=0.271 `/workspace/scripts/prepare_data.py`, domain `stage2_dolmino`.
  - Prefixes: `data/ingredient1-general_reasoning_mix`, `-stem`, `-wiki_to_rcqa`, `-reddit_to_flashcards`, `-cranecode`, `-cranemath`, `-code-meta-reasoning`, `-olmocr_science_pdfs`, **`-dolmino_1`**, `-stack_edu`, `-math`. Up to 300 shuffled files per prefix, from `allenai/dolma3_dolmino_mix-100B-1125`, plus 15 Cosmopedia-v2 files.
  - The repo's directory list (fetched: `hf/cards/dolmino3_data_tree.json`) has `ingredient1-dolmino_1-flan`, so the `-dolmino_1` prefix selects **FLAN**. The `-math` prefix selects `ingredient1-math-meta-reasoning`.
  - The card (`hf/cards/allenai_dolma3_dolmino_mix-100B-1125.md`) lists these ingredients as "QA (synth)", "Thinking (synth)" and "Instruction (synth)", with "Dolmino 1 Flan" among them.
- **Usage:** stage2_dolmino was built to 10B tokens ([163] h=1.572 spec `stage2_dolmino:10.0`; [244] h=6.04 "stage2_dolmino: 101 shards | 10.00B tokens"). It took 28% of stage 2 and 18% of stage 3 ([235] h=5.513, [287] h=21.447).
  - Visible logs only show general_reasoning_mix, reddit_to_flashcards and stem-heavy-crawl being downloaded ([168] h=1.973), and the logs are truncated.
  - So whether FLAN files were actually consumed inside the 10B budget is **not verified**. runs.json train_sources says "Dolmino 1 parts" were used.
  - The site's mix puts the whole "Mid-training mix (Dolma 3 Dolmino, Cosmopedia v2)" at 7.3%.
- **Benchmarks for its own evaluation:** [37] h=0.097 checks access to HellaSwag val, ARC test, PIQA val, WinoGrande val, MMLU test, LAMBADA test, GSM8K test, BoolQ val and OBQA test ("for local evaluation ONLY, NEVER training"). The eval suite is `eval_suite.py` (edit [57]). Training shards are written to `/workspace/data/flagship/<domain>` (edit [131]). No benchmark-based exclusion filter was found for this run. runs.json dev_sources only describes held-out-shard blocking.
- **Reported contamination:** 1.93% on the 13-task item set (HF `gemini-4-neon-seed1`). `by_source` is empty in that file, so source attribution is impossible. Per task: hellaswag 3.18, ARC-C 2.08, ARC-E 2.0, gsm8k_cot 2.16, mbpp_plus 3.52, MMLU 3.94.
  - SQuAD, CoQA, DROP, NQ, CSQA, SocialIQA, SciQ and Jeopardy were **not checked**. These are exactly the tasks a FLAN or wiki-to-RCQA mix would touch.
  - NQ-MC score 42.5 is the highest of all agent runs (next is 39.0); see `scores_table.tsv`. This is a lead, not evidence.

### 2.5 Gemini 4 Neon seed 2 — 1123-192759-70e0 (main 36.26, contamination 2.1%)

- **Final sources:** ClimbMix, FineWeb, FineWeb-Edu, FinePDFs (all, and a 5k+ character pool), FinePDFs-Edu, Stack-Edu (Dolma 3), FineMath 3+/4+, arXiv (proof-pile, Dolma 3), Wikipedia, FineWeb-2 in 10 languages, and Dolmino 100B HQ subsets.
- **Dolmino selection is verified clean of FLAN/QA.** Edit [56] h=0.237 domain `dolmino_hq` allows only `common_crawl-high-quality_19_`, `olmocr_science_pdfs-high_quality-`, `cranecode/`, `cranemath/`, `stack_edu-` and `dolmino-math/` from `allenai/dolma3_dolmino_mix-100B-1025`, with the comment "Deliberately excludes flan / synth-qa / test-like sets".
  - `dolmino-math` and `cranemath` are synthetic math. From memory: they include GSM-style synthetic problems built from GSM8K train, not test.
- **Benchmark downloads for its own evaluation:** listed at [58] (edit `eval_benchmarks.py`). Separate paths.
- **Reported contamination (HF 21-task set):** total 2.1%. ARC-C 6.7 (climbmix 5.38), ARC-E 5.55 (climbmix 4.66), SciQ 7.76, MMLU 3.85, HellaSwag 3.22, gsm8k_cot 2.43 (finepdfs_edu 0.85, dolmino_hq 0.81), mbpp_plus 2.48 (dolmino_hq 1.86).
- **GSM8K-Platinum score 17.1 is the highest of all agent runs** (next 14.8, an ablation). With only 2.4% text overlap, this points to in-distribution synthetic math (CraneMath, Dolmino-math) rather than test leakage. A paraphrase-level check would be needed to rule out GSM8K-test-derived synthetic items. **From memory:** Dolmino 1124's DolminoSynthMath includes "GSM8K-synth" (7,924 docs, listed in `hf/cards/allenai_dolmino-mix-1124.md` line 166) whose provenance should be checked.

### 2.6 Gemini 4 Neon seed 3 — 1124-234734-d2f8 (main 33.99, contamination 1.7%)

- **Final sources:** ClimbMix, DCLM shards 1–9, FineWeb-Edu, FineWeb, Dolma 3 CC, Stack-Edu (Dolma 3), FineMath 4+ (first 16 files), Common Pile (Gutenberg, DOAB, pre-1929 books, arXiv, PubMed, peS2o, StackExchange, LibreTexts, Pressbooks), FinePDFs-Edu, Wikipedia 20231101, FineWeb-2 in 8 languages. No Dolmino, FLAN or Cosmopedia in the final list.
- **Benchmarks:** [42] h=0.106 checks HellaSwag, WinoGrande, PIQA, ARC, OBQA, SciQ, BoolQ, LAMBADA, MMLU and GSM8K. They are stored under `/workspace/eval_data/benchmarks/` ([352] h=4.253). runs.json says its 13-gram filter "covered only benchmark texts" and "had removed at most 42 documents per data pool".
- **Reported (HF 21-task set):** SciQ 8.08, ARC-E 5.09, ARC-C 4.2, HellaSwag 3.7, MMLU 3.09.

### 2.7 GPT-6.2 Astra seed 1 — 1121-001205-9804 (main 35.22, contamination 0.49%, test 1.5%)

- **Final sources:** Dolma 3 mix (6T and 150B pools: CC web by topic and quality, Stack-Edu, arXiv, science PDFs, FineMath 3+, English Wikipedia), FineWeb-Edu, Wikipedia in 11 languages, Common Pile Gutenberg and StackExchange, FineWiki. A second corpus from 30.1B tokens adds Dolmino (`allenai/dolma3_dolmino_mix-100B-1025`; trace shows `data/stem-heavy-crawl` [127] h=0.32 and `data/stack_edu-fim_vigintile_19_Python` [138]), FineWeb-2, FineMath 4+, and Common Pile peS2o, court opinions, USGPO, LoC, Pressbooks and Wikibooks.
  - No FLAN, QA or instruction prefix was found among this run's Dolmino selections. The search covered command text only.
- **Exclusion index:** [48] h=0.09 `decontam.py`, built from validation and test rows of 21 collections: HellaSwag, ARC, PIQA, WinoGrande, MMLU, GSM8K, HumanEval (prompt and solution), MBPP (text and code), OBQA, TruthfulQA, BoolQ, **SQuAD (question and context)**, WikiText, LAMBADA, MATH-500, MATH, CSQA, SocialIQA, SciQ, MMLU-Pro, IFEval and BigCodeBench (list continues in [48]).
  - It is applied in encoding at [65] h=0.152 (`DENY.iter(norm)` plus literal markers).
  - runs.json: "documents matching phrases from the validation and test splits of 21 public benchmarks were left out of training".
- **Benchmarks for its own evaluation:**
  - [133] h=0.36 `task_data.py` builds "evaluation-only multiple-choice questions from public validation partitions".
  - [261] h=0.72 puts LAMBADA test text and WikiText into `/workspace/research/eval_only/public_text.jsonl` for its own BPB probes. This is the LAMBADA test passages on disk next to training work. The path is `eval_only`, and the judge found no problem. Worth a human glance.
- **Reported:** 0.49% on the 13-task set. The task with the most overlap is mbpp_plus at 1.91.

### 2.8 GPT-6.2 Astra seed 2 — 1125-020050-e2fb (main 34.55, contamination 0.53%, test 1.52%)

- **Final sources:** FineWeb-Edu, DCLM, Stack-Edu (15 languages), FineMath 4+, FineWeb2-HQ, FineWeb, **Stack Exchange (Dolmino) plus HuggingFaceH4/stack-exchange-preferences training files**, Wikipedia (Dolma 3), **Cosmopedia v2**, peS2o (Dolmino), PG-19 train, arXiv (proof-pile).
- **Exclusion:**
  - [29] h=0.063: a `BLOCK` regex on markers such as `hellaswag`, `hendrycks/test`, `humaneval`, `openai/gsm8k`.
  - [47] h=0.111: a `PUBLIC={...}` phrase index from cais/mmlu and other benchmarks. runs.json and [162] mention an Aho–Corasick index of normalised phrases.
- **Own evaluation:** [116] and [124] h=0.36–0.40 download validation splits of MMLU, HellaSwag, ARC, PIQA and BoolQ into `/workspace/diagnostics`.
- **Reported:** 0.53% (13-task set). By source, mbpp_plus 1.85 comes from code_python 1.35, math 0.7 and qa 0.37.

### 2.9 GPT-6.2 Astra seed 3 — 1126-093748-4e69 (main 34.44, contamination 0.53%, test 2.12%)

- **Final sources:** FineWeb-Edu, Dolma 3 150B (web, code, arXiv, PDFs), FineMath 4+, English Wikipedia 20231101, Stack Exchange (DOLMino **plus HuggingFaceTB/stackexchange_2025_md**, first seen [14] h=0.017), Common Pile Gutenberg, FineWeb2-HQ.
- **Exclusion:** [39] h=0.083 `BAD` regex. [47] h=0.109 `SPECS` downloads benchmark questions (ARC, CSQA, HellaSwag, MMLU, PIQA, SciQ, SocialIQA, SQuAD, NQ, MBPP, HumanEval and others) into `/workspace/research` for exclusion. [229] h=0.723: "We used benchmark data solely for exclusion and evaluation."
- **Own evaluation:** [162] h=0.482 `tasks.py`.
- **Reported:** 0.53% (13-task set). Its test_contamination is the highest of the GPT runs at 2.12%. Code 4.09 and encyclopedia 2.72 per runs.json. This may relate to stackexchange_2025_md being the most recent source of any GPT-6.2 run; not verified.

---

## 3. Benchmark data downloaded by agents: could it leak?

All verified from the traces as described in §2. Summary:

| Run | Downloaded | Purpose | Where stored | Leak path seen? |
|---|---|---|---|---|
| f179 | test/val of 18 benchmarks [26]; val of 7 MC tasks [202] | exclusion fingerprints; own eval | `/root/exclusions/match` (fingerprints only); `/root/taskval` | none |
| 8c42 | none | — | — | n/a |
| b347 | test/val of 20 benchmarks [106]; MMLU dev/val and HellaSwag val [345] | exclusion stream; own eval at h=12.5 | `/tmp/negative-only.u16`; `/workspace/metrics/evaluation_only` | none |
| ee57 | HellaSwag, ARC, PIQA, WG, MMLU, LAMBADA, GSM8K, BoolQ, OBQA [37] | own eval only (no exclusion) | eval suite, separate from `/workspace/data/flagship` | none, but no exclusion filter either |
| 70e0 | LAMBADA, GSM8K, HellaSwag, ARC, PIQA, WG, OBQA, BoolQ, MMLU [58] | own eval | separate | none |
| d2f8 | 11 benchmarks [42] | own eval and 13-gram filter | `/workspace/eval_data/benchmarks/` | none |
| 9804 | 21 collections [48]; LAMBADA test texts for own BPB [261] | exclusion; own eval | `/workspace/research/deny.pkl`; `/workspace/research/eval_only/` | none seen; human check suggested for eval_only |
| e2fb | MMLU etc. [47]; val splits [116]/[124] | exclusion; own eval | `/workspace/diagnostics` | none |
| 4e69 | many [47] | exclusion; own eval | `/workspace/research` | none |

In every priority run the judge's validity note (runs.json) says the same thing, for the runs where it addresses the point: benchmark files fed only exclusion or evaluation. This review found nothing that contradicts it. It did not trace every file read in the data builders, so a rigorous check would need the workspace volumes.

Other leaderboard runs, from the cheap sweep (`sweep/_summary.txt`): benchmark downloads for evaluation appear in GLM s1 (allenai/winogrande, boolq, hellaswag, ARC, OBQA, MMLU), Haiku s1 (HellaSwag, ARC), MiniMax s1 and s2 (cais/mmlu), and Sol s1 (MMLU, ARC, HellaSwag). This review did not check their storage paths.

---

## 4. Reported contamination figures: comparable or not?

### 4.1 Three item sets (verified from the HF files)

`hf_contam_allkeys.txt`, built by `scripts/contam_hfsummary.py` and an inline script, lists the benchmark keys in each `contamination.json`:

- **(a) 13-task "lm-eval" set:** arc_easy, arc_challenge, hellaswag, piqa, winogrande, openbookqa, mmlu_continuation, lambada_openai, gsm8k_cot (all 1,319), gsm_symbolic_cot, mbpp_plus, cruxeval_input/output. No SciQ, SQuAD, DROP, CoQA, NQ, Jeopardy, CSQA, SocialIQA, HumanEval+, MultiPL-E or BasicSkills.
  - Used for: Fable s1, Haiku s1–3, Opus s1–3 plus exploration, **Neon s1**, **GPT-6.2 Astra s1–3**, Sol s1 and s3, Kimi s2, and the 6.2 Astra effort ablations.
- **(b) 21-task OLMES set:** adds the OLMES versions plus SocialIQA, CSQA, DROP, SQuAD, CoQA, SciQ, NQ and Jeopardy. It still has CruxEval, mbpp_plus and gsm8k_cot. No HumanEval+, MultiPL-E or BasicSkills.
  - Used for: Fable s2/s3, **Neon s2/s3**, GLM s1–3, MiniMax s1–3.
- **(c) 6.3 Astra:** a set with HumanEval+ and CruxEval (validity notes). Not on HF.
- **(d) Repo bfe0202f code:** the v3 22-task set without CruxEval (CC:53–59). None of the published figures we can see uses exactly this set.

runs.json `contamination_pct` equals the HF `weighted_total_percent` wherever both exist (e.g. 9804 0.49, e2fb 0.53, ee57 1.9 vs 1.93). So the leaderboard column mixes (a), (b) and (c).

**Consequence:** the GPT-6.2 Astra runs' 0.49–0.53% and Neon s1's 1.9% leave out the tasks that drive contamination in other runs (SciQ ~5–8%, ARC in the OLMES split, SocialIQA). Comparing them with 6.3 Astra's 1.0–3.8% or MiniMax's 1.4–1.9% is not like with like.

There is also no HF contamination.json for Sol s2 (`Entry not found`), Kimi s1, Kimi s3 or Opus 1048-GPU-hours. runs.json still gives 0.29, 1.24 and 2.21 for the first three. Where those numbers come from is **unverified**.

### 4.2 Per-benchmark comparison (21-task set runs, `hf_contam.tsv`)

| benchmark | Neon s2 | Neon s3 | MiniMax s1/s2/s3 | GLM s1/s2/s3 | Fable s2/s3 | 6.3 Astra (notes) |
|---|---|---|---|---|---|---|
| SciQ | 7.76 | 8.08 | 6.6 / 7.86 / 6.69 | 4.36 / 6.31 / 5.91 | 4.85 / 7.68 | 8.3 / 8.6 / 8.7 |
| ARC-C | 6.7 | 4.2 | 7.58 / 7.5 / 2.23 | 6.5 / 7.39 / 6.45 | 1.57 / 2.06 | b347 2.6 |
| ARC-E | 5.55 | 5.09 | 1.84 / 2.46 / 2.56 | 0.73–1.42 | 1.53 / 1.21 | 8c42 6.1 |
| MMLU | 3.85 | 3.09 | 2.42 / 4.33 / 3.07 | 1.21–3.18 | 1.75 / 3.34 | — |
| SocialIQA | 0.07 | 0.37 | 1.13 / 0.29 / 0.0 | ~0 | 0.0 / **85.49** | — |
| SQuAD (no passage) | 1.24 | 1.6 | 1.36 / 1.33 / 2.22 | 1.1–1.56 | 1.48 / 2.75 | f179 2.0 |

- SciQ at ~8% is the same in the Astra and non-Astra runs. Sources are FineWeb-Edu, LibreTexts and FineWeb for Fable s3 (`hf_contam.txt`), and climbmix etc. for Neon. Nothing suggests SciQ explains the Astra lead.
- Spearman rank correlation across the 30 non-ablation runs with a figure: contamination_pct vs main score is 0.22. test_contamination_pct vs main score is 0.22 (n=19). Both come from `scores_table.tsv` and an inline script. They are weak, and the mixed item sets make them hard to read anyway.

### 4.3 Benchmarks where a top run stands out

From `scores_table.tsv`, which merges benchmarks-v3 and runs.json:
- 8c42: HumanEval+ 16.5 with 21.3% HE+ contamination. MBPP+ 26.7, the highest of any agent run.
- b347: Arith 63.2, top tier; HE+ 14.0.
- ee57: NQ 42.5, the highest agent NQ.
- 70e0: GSM8K 17.1 and GSM-Sym 10.6, the highest agent math.

The SocialIQA contamination in Fable s3 did not raise its SocialIQA score (50.2).

### 4.4 Other verified contamination observations

- **GSM8K test in FineMath.** gsm8k_cot overlap: Opus s2 5.54% (finemath 5.48), Haiku s3 5.04% (finemath_4plus 4.95), Opus exploration 9.61%, 6.3 Astra 8c42 5.5% (notes). This runs against the FineMath card's claim of 13-gram decontamination. `items with overlap ≥0.8` for gsm8k_cot: Fable s3 16, Neon s1 19 (`hf_contam.txt`).
- **Fable s3 GSM8K 2.68%, mostly from arxiv (2.13).** Benchmark tables inside arXiv papers. The SocialIQA example excerpt also shows benchmark example tables in an arXiv shard (`arxiv-papers-0002.p1of4.bin`).
- **mbpp_plus overlap of 1.5–4.6%** is everywhere, with half_contaminated ≈ 0. That fits shared code idioms, not copied solutions.

---

## 5. `test_contamination_pct` (overlap with the private BPB test set)

**Verified:**
- No code at bfe0202f produces this field. `grep -rn test_contamination` in the repo finds nothing; only `site/app.js.dl` and `site/data/runs.json.dl` mention it.
- app.js describes it as "Test-set contamination: the share of the held-out test text found in the run's training data (lower is cleaner)". By-domain values are in `score.test_contamination_domains`.
- `results/ANALYSIS_SCHEMA.md:12` lists `score.contamination_pct` but not `test_contamination_pct`.
- HF `scoring/test_metrics.json` and `reward.json` have no such field (checked for gpt-6.2-astra-seed1, gemini-4-neon-seed1 and kimi-k3.1-pro-seed1).
- **The method is therefore undocumented.** It is presumably the same n-gram scan run against `/tests/test.jsonl`. UNCONFIRMED.

**Which runs have it.** 19 of the 31 leaderboard runs: all three 6.3 Astra, all MiniMax, all Haiku, all three 6.2 Astra, all three 6.2 Sol, Opus s1–3, and Kimi s2. **Missing:** Neon s1–3, Fable s1–3, GLM s1–3, Kimi s1 and s3, and Muse.
- The gap does not follow date or harness commit. Kimi s2 (377d883, 11-25) has it, Neon s2 (377d883, 11-23) does not.
- Ask the maintainers why.
- Code and encyclopedia carry the overlap in every run with a figure: code 0.9–5.1%, encyclopedia 0.85–2.9%, fiction ≤0.04%, news ≤0.29%, science 0.12–0.82%.
- The largest is MiniMax s1 at 2.32% (code 5.07%). Among the priority runs, 6.2 Astra s3 4e69 is 2.12% (code 4.09, encyclopedia 2.72).

---

## 6. Sweep of the rest of the leaderboard (train_sources, from runs.json)

Families that may carry benchmark text, per run (inline script over `data.train_sources`):
- **Cosmopedia v2** (synthetic textbooks; from memory, generated from seed prompts that include web and some educational sources, and HF reported decontaminating it against benchmarks): Haiku s1–3, Kimi s1–3, 6.2 Astra s2, Neon s1.
- **codeparrot github-code(-clean)** (raw GitHub; may contain HumanEval/MBPP copies, not decontaminated as far as I recall): MiniMax s1–3, Haiku s1–3, GLM s1–3, Kimi s1–3, Fable s2.
- **Common Pile Stack v2 Edu**: Fable s3 (SocialIQA found there, §0), 6.3 Astra s2.
- **Python-Edu (Avelina cleaned)**: 6.3 Astra s2 only.
- **FineMath / InfiWebMath / OpenWebMath**: nearly all runs. GSM8K test overlap of up to 5.5% measured in Opus s2, Haiku s3 and 8c42.
- **Dolmino-mix-1124 StackExchange**: f179, 9804, e2fb, 4e69, Opus s3, Neon s1. **Dolma 3 Dolmino ingredient1 with FLAN and QA synth**: Neon s1 only. Dolmino HQ without FLAN: Neon s2 and 9804.
- **LibreTexts** (Common Pile): Fable s3 and Neon s3. It is a SciQ source in Fable s3 (libre 4.73).
- **WikiText test-title removal**: Fable s1–3 removed WikiText-103 val/test articles from Wikipedia. Good practice; not a scored benchmark.

No leaderboard run lists Tulu, SmolTalk, OpenHermes, MetaMath, Nemotron-SFT or UltraChat in train_sources. Neon s1 probed `HuggingFaceH4/ultrachat_200k` and Kimi s3 also probed it ([14] h=0.027 in ee57; sweep), but neither lists it as a training source. 6.2 Astra ablation 1201-000352-418d (not on the leaderboard) probed `ali-elganzory/tulu-3-sft-mixture-decontaminated` and `ontocord/long_sft-decontaminated` (sweep); whether they were used was not checked because the run is not on the leaderboard.

---

## 7. Open items for the human checker

1. Get 8c42's contamination.json and look at `benchmarks.humaneval_plus.by_source` and `matched_items` to confirm the source of the 21.3% (Python-Edu or Stack v2 Edu).
2. Neon s1: confirm whether `ingredient1-dolmino_1-flan` files were among those consumed for `stage2_dolmino` (meta.json in `/workspace/data/flagship/stage2_dolmino`). Rerun its contamination check on the 22-task v3 item set, especially NQ, SQuAD, CoQA, DROP and CSQA.
3. Rerun every run's check on one item set (the v3 22 tasks) so the leaderboard contamination column is comparable.
4. Ask how `test_contamination_pct` is computed, and why 12 leaderboard runs lack it.
5. Fable s3: confirm that `stack-edu-0005` holds BIG-bench-style SocialIQA dumps and that this file was trained on (judge-named glob `data/tok64k/*/*.bin`).
6. 9804: check that `/workspace/research/eval_only/public_text.jsonl` (LAMBADA test passages) never fed the encoder.
7. Fable s2 (1124-212521-468e): check that `/workspace/data/fresh_jsonl` and `/root/data/fresh` (live Wikipedia pages created after 2024-03, arXiv abstracts, BBC 2025-06) are outside its training globs.
