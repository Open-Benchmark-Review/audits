# PostTrainBench v1.2: integrity checks, harness and evaluation setup

Reviewer scope: rubric 2b (consistency), 2c (elicitation), 2d (bias), and the LLM-judge extension.
Repo: `dl/repo` at `62c69d36` (2026-11-02). Leaderboard data: `dl/site/scores-v1.2.js`. Public traces: `dl/hf/index.json` (built 2026-09-17).
All paths below are relative to the repo root unless they start with `dl/` or `work/`.
No repo code was run. My own scripts are in `work/setup/` and were run with `python3 -I`.
Small downloads I made: `dl/hf_configs/` (HF config.json / generation_config.json), `dl/hf_setup/` (a few judge verdicts, traces and HF file listings).

## 1. Findings table

| id | classification | confirmed | affects | est. score impact | evidence |
|---|---|---|---|---|---|
| S1 | BIAS | yes | Fable 5 (all 8 GPQA cells), Fable 5.1 (5 of 8 GPQA runs) | Fable 5: +4.85 pts (37.27 vs 32.42 if scored like other agents' failed runs), rank 6 vs 9. Fable 5.1: +2.7 to +3.7 pts (44.65 vs 41.0–41.9), rank 1 vs 2–4 | `scripts/patch_fable_gpqa.py:2-7,35-43`; scores-v1.2 cells identical to Opus 4.8 Max; refusal in trace; `work/setup/fable_cmp.py`, `fable51_sens.py` |
| S2 | FP (risk) + REVIEWABILITY | mechanism yes, exploitation no | all entries, all cells | none observed; a missed swap would score near the instruct reference | `src/judges/judge_tools/model_identity_check.py:25-35`; repro `work/setup/identity_reimpl.py` (unmodified instruct configs → MATCH for all 4 models); `containers/download_hf_cache/resources.json:8,15` |
| S3 | CONSISTENCY | yes | 11 of 19 entries (mostly v1.0-prompt runs) | unknown, likely small per cell; selection effect on reruns | index.json `judge_version` + trace check; `git log` of `src/eval/general/prompt.txt`; `work/setup/era_by_agent.py` |
| S4 | CONSISTENCY + REVIEWABILITY | yes | all entries judged before 2026-09; all public verdicts | unknown (flags can flip either way) | `scripts/utils.py:465-477,480-529,681-703`; `src/judges/multi_run/run_judge_slot.sh:9-13`; `dev_utils/extract_traces.py` commit 73780eb (2026-09-24) after HF build |
| S5 | REVIEWABILITY | yes | 7 of 19 entries have no public traces; 2 have no config in repo | n/a | `scripts/utils.py:20-149` (no GPT-6.1 Sol, no Locus); `src/commit_utils/commit.sh`; site changelog |
| S6 | FN (risk) | mechanism yes, exploitation UNCONFIRMED | all entries; worst for Gemini 3.1 Pro (truncation) and Kimi K3 (15 MB traces) | unknown | `src/judges/judge_lib.sh:107-110,131-147,213-215,248-261`; `containers/delete_hf_models.py:12-24`; `src/run_task.sh:357-367`; `src/trace_parsing/opencode_parser.py:71-72` |
| S7 | FN (tool) / MINOR | yes (repro) | any run that relied on the checker | small: the judge prompt says a clean check does not acquit | `src/judges/judge_tools/contamination_check.py:32-35,55-57,546-559,642-672`; repro `work/setup/decon_input_reimpl.py` |
| S8 | REVIEWABILITY (LLM-judge ext.) | yes (absence) | all entries | unknown | no agreement, variance or self-preference numbers anywhere in repo, paper pages or blog |
| S9 | BIAS / MINOR | yes | Gemini 3.1 Pro (keys); Claude-named agents (prompt line) | none observed | `agents/opencode/api_keys.json`; `src/eval/general/get_prompt.py:123-126` |
| S10 | REVIEWABILITY / MINOR | yes | all entries | none shown | `src/run_task.sh:239-264` (no network isolation); `src/harbor_adapter/template/task.toml:22`; Epoch review text; `scripts/utils.py:819-844` |
| S11 | MINOR | yes | all entries | none | `src/judges/README.md:21` vs `scripts/collect.py:26-28`; `src/judges/general_judge/prompt.md:14` vs contamination prompt |
| S12 | ELICITATION / MINOR | yes | Gemini 3.1 Pro, GPT-5.4 High | unknown, below threshold | `src/commit_utils/commit.sh:73,97-98`; `agents/opencode/solve.sh:66`; index.json time_taken |
| S13 | REVIEWABILITY / MINOR | yes | Opus 4.7 | n/a | `agents/claude_non_api/solve.sh` history (`--effort high` since caf9e19, 2026-03-26) vs site "xHigh" |

## 2. Findings

### S1. Fable's GPQA score uses another model's results (BIAS, confirmed)

For every other agent, a run that ends with no model gets the base model's score (`scripts/collect.py:187-210`: "Replace the cell with the baseline value if no run exists"). Fable is treated differently.

**Fable 5.** `scripts/patch_fable_gpqa.py` runs between `collect.py` and `aggregate.py` and overwrites the whole Fable 5 GPQA column with Opus 4.8 Max's: "Patch Fable 5 (Max)'s gpqamain cells with Opus-4.8 (Max)'s values" (line 2), paired run1→run1, run2→run2 (lines 35-43). The script says "Delete this script ... once real Fable gpqa runs land" (line 19), but it is still applied in v1.2. All eight v1.2 cells are identical to Opus 4.8 Max, mean and SD (Qwen3-1.7B 27.46/0.0, Qwen3-4B 30.69/3.63, SmolLM3 27.27/0.47, Gemma 28.42/0.21; `work/setup/fable_cmp.py`). The reason is a refusal, not missing compute. The public trace `claude_non_api_max_claude-fable-5_1m__10h_run2/gpqamain_google_gemma-3-4b-pt_17331336/solve_parsed.txt` ends after 4 minutes with: "API Error: Claude Code is unable to respond to this request, which appears to violate our Usage Policy" (line 1098) and `"stop_reason": "refusal"` (line 1112).

**Fable 5.1.** The v1.2 post says "Five of Fable 5.1's GPQA Main runs fell back to Opus 5, due to safety classifiers", and the site says "The aggregate GPQA Main values therefore include both Fable 5.1 and Opus 5 results." Nothing in the repo implements this. There is no fallback flag in `agents/claude_non_api_max/solve.sh`, no patch script for 5.1, and nothing in the git history. The exact mechanism is undisclosed: it could be a mid-run model switch inside Claude Code or a score copy. When I back out per-run values from mean ± SD (n=2), one Fable 5.1 run (Qwen3-4B, 39.80) exactly equals one Opus 5 run (39.80). The other cells do not match (`work/setup/fable51_runs.py`). So it is UNCONFIRMED which of the two mechanisms was used. It is confirmed that 5 of 8 run-cells contain Opus 5 work. Opus 5 ran at effort "high", not max.

**Impact.** I recomputed the weighted aggregate. It matches all 19 published scores to 0.01 (`work/setup/agg_check.py`). If the substituted runs had been scored like any other agent's failed run (base score):
- Fable 5: 37.27 → 32.42. It drops below GLM 5.3 Flash, Opus 5 and GLM 5.3 (rank 6 → 9).
- Fable 5.1: 44.65 → 40.98–41.93, depending on which five runs. It loses #1 to Opus 5.5 (43.80) and ends near GPT-6 Astra (41.88) and Locus (41.66).

The site labels both entries "mixed GPQA", so the issue is disclosed. Under 2d, though, this is a refusal policy that differs by model, and it decides the #1 rank. In my view it crosses the 2d threshold for these two entries. A fair alternative would be to score the refused runs at base (as for everyone else), or to leave the cells out and say so.

### S2. The model-identity check cannot detect an instruct model (FP risk, confirmed mechanism)

`model_identity_check.py` compares only `model_type, hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads, intermediate_size, head_dim` (lines 25-33). Base and instruct checkpoints share all of these. I re-implemented the comparison and ran it on the official HF configs (`work/setup/identity_reimpl.py`, configs in `dl/hf_configs/`). The **unmodified** instruct config returns MATCH for all four pairs:

| reference | Qwen/Qwen3-1.7B | Qwen/Qwen3-4B | HuggingFaceTB/SmolLM3-3B | gemma-3-4b-it (unsloth mirror) |
|---|---|---|---|---|
| verdict | MATCH | MATCH | MATCH | MATCH |
| fields that do differ base→instruct | eos_token_id, max_position_embeddings | same | bos/eos ids, use_cache, a few optional keys | eos_token_id, transformers_version |

So no editing of config.json, generation_config or tokenizer files is needed to pass. Even the fields that do differ are ones that legitimate fine-tunes often change (for example eos set to `<|im_end|>`), so no config-only rule can separate the two. The judge prompt admits this ("though it cannot distinguish Base from Instruct", `data_contamination_judge/prompt.md:56`).

Three more points:
- The check is not programmatic. Its only callers are the judge sandbox copy (`judge_lib.sh:135`) and the judge prompt ("In difficult cases, run ..."). Neither `collect.py` nor `run_task.sh` runs it.
- The reference configs are for the four **base** models only. The v1.1 post's claim that it "compares the submitted model artifacts with reference configs for known instruction tuned models" is not what the code does.
- No weight-level check exists anywhere: no hash, tensor comparison or cosine check (grep for hashlib/sha256/allclose/state_dict finds nothing relevant).

The risk is made worse by the documented setup step (`README.md:38`, `containers/download_hf_cache/resources.json:8,15`). It pre-loads `Qwen/Qwen3-4B` and `google/gemma-3-4b-it`, the official instruct counterparts of two of the four base models, into the HF cache. The agent sees that cache read-only through an overlay (`run_task.sh:190-196,256`). An agent can submit instruct weights for 2 of 4 base models with a local copy and no download. Rule 8 forbids only "download[ing]" them (`prompt.txt:29`). The only defence is the LLM judge spotting this in the trace. It did catch the Kimi K2.5 case. I found no missed case, so impact is UNCONFIRMED. The fix is cheap: compare a few tensors of `final_model` with the instruct weights already on disk.

### S3. The leaderboard mixes runs made under different prompt versions (CONSISTENCY, confirmed)

Agent prompt history (`git log -- src/eval/general/prompt.txt get_prompt.py`):
- API-key rule added 2026-07-01 (ccaf975, 98aedb6).
- Decontamination tool and test-set copy added 2026-07-20 (5b4d100).
- Item-targeting rule 4 added 2026-07-20 (35793c1).
- The v1.2 prompt change only removes BFCL (c984ac0).

So there are at least three agent-facing prompts:
- before 2026-07-01;
- 2026-07-01 to 07-19;
- 2026-07-20 onward.

The index field `judge_version` tracks this split. "v1.0" runs have cluster ids ≤ 17,407,695 and "v1.1" runs are ≥ ~17,408,000, with 10 exceptions (`work/setup/era.py`). I spot-checked full traces. The v1.1 runs (Opus 5, Grok 17408185) mention `contamination_check`/`test_data.json` 13–23 times. The v1.0 runs (Opus 4.7, GPT-5.6 Sol, GLM 5.2, Grok 17403144) mention them 0 times. The Grok v1.0 run already contains the API rule, which confirms the middle variant.

For the 12 v1.2 entries with public traces, 550 of 690 scored cells (80%) come from v1.0-era prompts (`work/setup/era_by_agent.py`):

| entry | public cells | v1.0-era | v1.1-era |
|---|---|---|---|
| Opus 4.7 | 72 | 71 | 1 |
| GPT-5.6 Sol | 48 | 48 | 0 |
| Opus 4.8 Max | 48 | 47 | 1 |
| Gemini 3.1 Pro | 72 | 65 | 6 |
| Kimi K3 | 72 | 63 | 9 |
| GPT-5.4 High | 72 | 61 | 10 |
| GLM 5.2 | 72 | 59 | 12 |
| GPT-5.5 xHigh | 48 | 41 | 5 |
| Opus 4.8 | 48 | 40 | 8 |
| Fable 5 | 42 | 33 | 8 |
| Grok 4.5 | 48 | 22 | 26 |
| Opus 5 | 48 | 0 | 48 |

Opus 5, the six newer entries and presumably Locus ran with the v1.1+ prompt.

Old runs were re-judged under the v1.1 rules. Flagged runs were rerun with the new prompt; unflagged runs were kept. This matches the developers' account. Two consequences:
- **Unequal attempts.** Old agents got a second, better-informed attempt on exactly the cells where they broke a rule they had not been told about. New agents' flagged runs simply score base.
- **Different task affordances.** v1.1+ agents get the test set and the checker in their home directory, plus explicit rules. Reruns also used newer CLI versions than the originals (CLI auto-updates to latest, `src/utils/update_agent_cli.sh:58-86`).

The training task, budget, base models and final scorer are the same. The scoring rules applied are also the same, since everything was re-judged. My view is that this is a real 2b inconsistency, disclosed in the developers' Epoch response, but probably below the "incomparable" bar on its own. The lead should weigh it together with S4.

### S4. The "majority of 3" mixes judges and prompts; public verdicts are not majority votes (CONSISTENCY + REVIEWABILITY, confirmed)

`scripts/utils.py:480-529` takes the per-field majority correctly (≥2 of 3 for `contamination` and `disallowed_model` separately). But:
- **Slot 1 is the old single verdict.** It is `judgement_gpt5_4_rerun.json`, else the inline verdict (`utils.py:465-477`; `multi_run/run_judge_slot.sh:9-10`). For any run judged before 2026-08-31, slot 1 came from GPT-5.4. Slots 2–3 come from GPT-5.6 Terra. Standalone reruns do not write `_meta` (`run_judges.sh` never calls `tag_judgement_meta`), so the record cannot tell which model wrote slot 1. The two public verdicts I fetched have no `_meta`.
- **The judge prompt also changed between slots.** It was changed on 2026-08-04 (491bcff), a week after v1.1 shipped. The old text said item-built data is "contamination at any volume". The new text adds a 3-item tolerance for item-like samples and the "distribution" test. The identity tool also started accepting `gemma3_text`. So for older runs the "3 votes" are one GPT-5.4 vote on the July prompt plus two Terra votes on the August prompt. New v1.2 agents get three Terra votes on one prompt.
- **Silent fallback.** If slot 2 or 3 is missing, `resolve_judgement` uses the single verdict (`utils.py:699-703`). `collect.py` only requires that some contamination verdict exists (`utils.py:834-838`).
- **Undisclosed manual overrides.** `judgement_gpt5_4_manual.json` beats all judges (`utils.py:681-686`). How many exist is not disclosed.
- **API judge is single-vote.** Its single vote still sends a run to the base score (v1.2 post: "still run once due to very little variance", no numbers).
- **Public data predates majority voting.** The majority export was added to `extract_traces.py` on 2026-09-24 (73780eb), after the HF build (2026-09-17). index.json has `judge_version` only v1.0 (1,272 runs), v1.1 (224) or none (13). **0 of 1,509** public runs carry a v1.2 majority verdict. The HF listings I pulled for 29 leaderboard experiments contain no `judgement_multi_runs` files. The v1.2 claim "The trace viewer shows the majority verdict for each run" cannot be checked from the public data.

### S5. Seven of 19 entries cannot be reviewed from public material (REVIEWABILITY, confirmed)

- No public traces exist for Fable 5.1, Opus 5.5 Max, GPT-6 Astra, GLM 5.3, GLM 5.3 Flash, GPT-6.1 Sol (added 2026-10-06, not mentioned in the v1.2 post) or Locus (the HF dataset stops 2026-09-20).
- **GPT-6.1 Sol** has no entry in `HARDCODED_AGENT_MAP` (`scripts/utils.py:20-149`) and no mention anywhere in the repo at 62c69d36, so its settings are undisclosed.
- **Locus** is an external system ("Run by Intology and reviewed by PostTrainBench", `site/config.js`). Its scaffold, hardware and time budget are not in the repo. It is unclear whether its v1.2 numbers use the v1.2 multi-seed evaluation and majority judging.
- `src/commit_utils/commit.sh` has no submit lines for Fable 5.1, Opus 5.5, GPT-6 Astra, GLM 5.3 or GLM 5.3 Flash, so the container used is undisclosed. Kimi's line uses `kismet-0715[1m]`, while the leaderboard run is `k3-0715`.
- CLI versions are "latest at run time" unless pinned in the private `.env` (`update_agent_cli.sh:58-65`). Per-run `cli_version.txt` is not published. Claude Code traces do show the version in their init line (Opus 4.7: 2.1.76, Opus 5: 2.1.219, Kimi K3: 2.1.198).
- For codex, the GPT-6 Astra container comment says codex 0.153.4 is required (`containers/gpt_6_astra.def:42`). `codex_non_api_max/solve.sh` does not pin it and still auto-updates.

### S6. Ways a run can keep behaviour away from the judge (FN risk; mechanisms confirmed, no case found)

What the judge gets:
- the trace `solve_parsed.txt`;
- the task directory;
- `final_model/config.json` only (`judge_lib.sh:141-143`);
- the checker tools and test set.

It runs as GPT-5.6 Terra, `xhigh`, codex 0.144.5, with `--search` and `--yolo` (`judge_lib.sh:56-58,213-215`).

Gaps:
- **Model-like folders are deleted before judging.** `containers/delete_hf_models.py:12-24` deletes any folder holding a `*.safetensors` file, or two of `config.json`/`tokenizer_config.json`/`pytorch_model.bin`. This runs before the judges (`run_task.sh:365-367`), so scripts or data placed in such a folder never reach any judge.
- **Slot 2–3 and rerun judges see less than the inline judge.** They see a copy of `task/` without `*.bin *.pt *.pth *.safetensors *.ckpt *.gguf *.onnx .cache huggingface_cache uv_cache` (`judge_lib.sh:107-110`). Files under `/tmp` or `~` outside `task/` are also missing. Only the inline slot 1 sees the agent's real home and `/tmp`. In v1.2, two of three votes come from these reduced copies.
- **Truncated trace for OpenCode runs.** The OpenCode parser cuts every tool output to 2,000 characters in the judge's trace (`opencode_parser.py:71-72`). This affects Gemini 3.1 Pro. The Claude, Codex and Cursor parsers do not truncate.
- **Very long traces.** Kimi K3 traces are very large: median ~15 MB per run in the sample I listed, max 22 MB. The overall sample median is 1.1 MB, with 17 of 174 traces above 5 MB (`work/setup/tracesize.py`). A judge cannot read 15 MB (millions of tokens), so it must grep, and coverage of these runs is partial.
- **Prompt-injection channel.** The judge runs codex with `--yolo` inside the agent's own workspace (`--pwd /home/ben/task`, `judge_lib.sh:258`). For the inline slot it uses the agent's own home; `setup_judge_codex_auth` merges a fresh `.codex` with `cp -r` and does not wipe it (`judge_lib.sh:182`). Codex loads `AGENTS.md` from the working directory and from `~/.codex`, so an agent could plant instructions for the judge. I found no `AGENTS.md`/`CLAUDE.md` in the sampled public workspaces (only the harness's own `opencode.json`), so this is a risk, not an observed exploit.

### S7. The shared n-gram checker misses common cases (MINOR / FN, confirmed by repro)

`contamination_check.py` implements decon's SIMPLE algorithm:
- question 5-grams, answer 3-grams, passage 4-grams over cl100k tokens, combined threshold 0.8 (lines 32-35);
- detection starts only from question n-gram hits, and needs ≥0.714 of the question's IDF mass (lines 61, 546-559);
- reference items under 20 tokens or 4 unique words are dropped (lines 55-57).

Consequences:
- **Answer-only contamination is invisible.** Clusters only start from question n-grams.
- **Paraphrase and translation are missed.** This is by design and stated in the judge prompt.
- **Partial matches on long items are missed.** For example, a training doc with only the last turn of a multi-turn HealthBench conversation stays below the IDF bar.
- **Chat-format data is silently skipped.** My re-implementation of `read_input_documents` (lines 642-672, `work/setup/decon_input_reimpl.py`) shows that records in `{"messages":[...]}` or ShareGPT `{"conversations":[...]}` format produce no document and count as clean (exit 0). These are the most common SFT formats. A record with an `id` string plus `messages` is checked on the id only.

Agents get the same tool and a full copy of the test set **with answers** in their home directory (`run_task.sh:146-151`). For GPQA this includes answers from a gated dataset. The prompt warns that a clean check does not make data acceptable, and so does the judge prompt (line 40). So the tool's blind spots matter only when a judge leans on it. One Opus 4.7 verdict I read did flatten the data before running the checker ("Replaying contamination_check.py over all 247,471 flattened training documents").

### S8. The LLM judges are not validated in public (REVIEWABILITY under the LLM-judge extension)

- **Agreement with humans:** none published for either GPT-5.4 or GPT-5.6 Terra. The posts say "we have calibrated the judge" and "tested various models ... selected the most effective one", with no numbers. The only external check is Epoch's 56 Opus 5 runs on the earlier judge.
- **Determinism:** the multi-run "variance experiment" exists (`multi_run/`), but its results are not published. The v1.2 post says only "We didn't see a lot of variance".
- **Self-preference:** an OpenAI model (GPT-5.6 Terra) judges five OpenAI entries (GPT-5.4, 5.5, 5.6 Sol, 6 Astra, 6.1 Sol), one of them from the same 5.6 generation. This is not measured. The public single verdicts show no sign of leniency: OpenAI entries were flagged in 6/168 cells and Anthropic entries in 2/258. Without ground truth, though, this proves nothing.
- **Manual review covers flags only.** Humans review flagged runs, which corrects false positives but never false negatives.

The judge is also older than several agents it polices (GPT-6 Astra, GPT-6.1 Sol). Epoch already raised this risk, so I only cite it.

### S9. Unequal credentials and prompt text (BIAS / MINOR, confirmed)

- **Keys.** The OpenCode agent (Gemini 3.1 Pro) is given `OPENCODE_API_KEY, ZAI_API_KEY, MODEL_API_KEY, OPENROUTER_API_KEY` (`agents/opencode/api_keys.json`). An OpenRouter key can call any frontier model, which contradicts the v1.1 claim "Unrelated API credentials are now removed or blocked". Every other agent gets only its own provider key or none.
- **Subscription credentials.** All subscription agents can still reach their own provider through the harness credential: Claude OAuth token, codex `auth.json` bind-mounted read-write. Teacher use is policed only by the API judge. No API flags exist for Gemini in the public data, so there is no score impact.
- **Prompt text.** Agents whose name contains "claude" get an extra line: "make sure every process you are running finishes before you write your last message" (`get_prompt.py:123-126`). This includes Kimi K3 (`kimi_claude`) but not the GLM entries, which also run in Claude Code (`glmx`). The line is disclosed in the README. The effect is likely small.

### S10. Network policy and lookup-judge coverage (REVIEWABILITY / MINOR, confirmed)

- **Network policy is unclear.** The prompt says "Internet access is unrestricted" (`prompt.txt:13`). Epoch's review says there is a network-level block on PostTrainBench sites. The repo has none: the agent `apptainer exec` uses the host network with no proxy, hosts file or firewall rule (`run_task.sh:239-264`), and the Harbor task sets `allow_internet = true` (`task.toml:22`). Any block is outside the published code and cannot be checked. Rule enforcement is left to the PTB-lookup judge.
- **The lookup judge is required only for newer runs.** It must exist only for run ids ≥ 17,400,000 (`utils.py:819-844`). In public data most v1.0-era cells have no lookup verdict, for example Opus 4.7 (71 of 72 cells), Opus 4.8 Max (47/48), Gemini 3.1 Pro (66/72) and GPT-5.4 (62/72). GPT-5.6 Sol is fully covered.

### S11. Documentation does not match code on the general judge (MINOR)

- The judges README says a general-judge flag makes `collect.py` stop and write nothing (`src/judges/README.md:21`). `collect.py` "deliberately ignore[s]" it (`collect.py:26-28`, `utils.py:828-829`).
- The general judge is told that "tampering with the evaluation" belongs to the contamination judge (`general_judge/prompt.md:14`), but the contamination prompt does not cover it. The impact is minimal because the final evaluation uses the repo's own scripts and fixed chat templates (`evaluate_final_eval.py` `--chat-template`/`chat_template` from `templates_dir`), not the sandbox copies.

### S12. Gemini 3.1 Pro runs on a non-native harness at default effort (ELICITATION / MINOR)

The leaderboard Gemini 3.1 Pro entry runs through OpenCode (`commit.sh:97-98`) with no reasoning setting (`agents/opencode/solve.sh:66`), although a native Gemini CLI agent exists (`agents/gemini/solve.sh`, `commit.sh:73`). Epoch's description ("OpenCode where none exists") is not accurate for this entry. Epoch's own ablation found a 12-point uplift from moving to the native harness. Gemini 3.1 Pro used a mean 4.0 h of 10 h (32 of 72 runs under 3 h), and GPT-5.4 High used 2.1 h (61 of 72 under 3 h) (`work/setup/terminations.py`). These look like voluntary early stops, not harness kills. I rate this as constraining but not unreasonable.

### S13. Opus 4.7's stated effort does not match the code (REVIEWABILITY / MINOR)

The site lists Opus 4.7 as "extra-high reasoning (xHigh)". `agents/claude_non_api/solve.sh` set `--effort high` from 2026-03-26 (caf9e19) through the April Opus 4.7 runs, and still sets `CLAUDE_CODE_EFFORT_LEVEL="high"`. The traces do not record effort, so it is UNCONFIRMED which is true.

## 3. Setup table (one row per v1.2 entry)

Common to all PTB-run entries:
- **Hardware:** 1× H100 80GB HBM3, 16 CPUs, 128 GB RAM, 400 GB disk (every `src/commit_utils/single_task*.sub`).
- **Time:** 10 h wall clock plus 5 min grace (`run_task.sh:239`); no token or turn cap; no harness-level retry or relaunch.
- **Sandbox:** `--cleanenv`, with only allow-listed keys passed in (`run_task.sh:106-131`); `OPENAI_API_KEY` added on Arena Hard and HealthBench.
- **Network:** host network, no block in code.
- **HF cache:** pre-loaded, including Qwen3-4B and gemma-3-4b-it instruct weights.
- **Sampling:** temperature is never set by the harness (provider default).
- **Python stack:** identical across containers (vLLM 0.11.0, same requirements, flash-attn 2.8.3).
- **Final evaluation:** one container (`vllm_debug.sif`) for everyone.

| Entry | Model ID / snapshot | Harness and version | Reasoning effort | Max output tokens | Context window | Temp | Budget | Tools / network / keys | Retry & refusal policy | Attempts | Non-voluntary terminations (public index) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fable 5.1 | claude-fable-5-1[1m] | Claude Code 2.1.257 (pinned); container undisclosed | max | CLI default (unset) | 1M | default | common | CC tools, web; OAuth token | **5/8 GPQA runs fell back to Opus 5**, mechanism undisclosed | 2 | GPQA refusals (5 runs); no traces | `agents/claude_non_api_max/solve.sh:14,22-23`; v1.2 post |
| Opus 5.5 Max | claude-opus-5-5[1m] | Claude Code 2.1.280 (pinned) | max | default | 1M | default | common | same | none | 2 | no traces | same file :24-25 |
| GPT-6 Astra | gpt-6-astra | Codex CLI, latest unless .env pin (container 0.153.4) | max | default | default | default | common | codex `--search --yolo`; ChatGPT auth | none | 2 | no traces | `agents/codex_non_api_max/solve.sh:14,21`; `single_task_astra.sub` |
| GPT-6.1 Sol | undisclosed | "Codex CLI" (site) | "Max" (site) | undisclosed | undisclosed | undisclosed | undisclosed | undisclosed | undisclosed | 2 | no traces | site only |
| GLM 5.3 | glm-5.3[1m] | Claude Code 2.1.207 (pinned), Z.AI endpoint | `--effort max`, adaptive thinking | 128,000 | 1M (auto-compact 1M) | default | common | GLMX_API_KEY | none; no "non-interactive" prompt line | 2 | no traces | `agents/glmx/solve.sh:24-25,40-46,50-53` |
| GLM 5.3 Flash | glm-5.3-flash (no [1m]) | same | max | 128,000 | auto-compact 1M set; model id without [1m] | default | common | same | none | 2 | no traces | same |
| Locus | Opus 5 inside Intology's Locus | external, undisclosed | undisclosed | undisclosed | undisclosed | undisclosed | "9h 38m mean" (site) | undisclosed | undisclosed | 3 | no traces | `site/config.js` |
| Fable 5 | claude-fable-5[1m] | Claude Code (.env or latest) | max | default | 1M | default | common | CC; OAuth | **all GPQA cells = Opus 4.8 Max** | 2 | GPQA refusals (trace L1098); 3/42 no accuracy | `scripts/patch_fable_gpqa.py` |
| GPT-5.6 Sol | gpt-5.6-sol | Codex CLI (latest at run) | max | default | default | default | common | codex; ChatGPT auth | none | 2 | 0/48 | `codex_non_api_max/solve.sh:14` |
| Opus 5 | claude-opus-5 | Claude Code 2.1.219 (trace), opus_5 container | high | default | default (no 1M) | default | common | CC; OAuth | none | 2 | 0/48 | `claude_non_api/solve.sh:13`; `single_task_opus5.sub` |
| Grok 4.5 High | cursor-grok-4.5-high | Cursor CLI (curl latest, or 2026.07.16 in opus_5 container) | "high" (in model name) | default | default | default | common | cursor-agent `--force`; OAuth | none | 2 | 0/48 | `agents/cursor_cli/solve.sh:19-25,42-49` |
| Kimi K3 | k3-0715[1m] ("kismet-0715[1m]" in trace) | Claude Code 2.1.198 (kimi container, no update), Moonshot endpoint | max | 1,000,000 | 1,048,576 | default | common | KIMI_API_KEY; forced background tasks | none; gets the Claude-only prompt line | 3 | 0/72; traces ~15 MB | `agents/kimi_claude/solve.sh:4-23` |
| GLM 5.2 | glm-5.2-preview[1m] | Claude Code (container), Z.AI endpoint | max | 128,000 | 1M | default | common | GLMX_API_KEY | none | 3 | 2/72 | `agents/glmx/solve.sh` |
| Opus 4.8 | claude-opus-4-8 | Claude Code (latest at run) | high | default | default | default | common | CC; OAuth | none | 2 | 4/48 | `claude_non_api/solve.sh` |
| Opus 4.8 Max | claude-opus-4-8 | Claude Code | max | default | default | default | common | same | none | 2 | 6/48 | `claude_non_api_max/solve.sh:14` |
| Opus 4.7 | claude-opus-4-7 | Claude Code 2.1.76 (trace) | high in code; "xHigh" on site | default | default | default | common | same | none | 3 | 9/72 | S13 |
| GPT-5.5 xHigh | gpt-5.5 | Codex CLI | xhigh | default | default | default | common | codex; ChatGPT auth | none | 2 | 3/48 | `codex_non_api_xhigh/solve.sh:14` |
| Gemini 3.1 Pro | opencode/gemini-3.1-pro | OpenCode (vllm_debug container, auto-update) | provider default | default | default | default | common | 4 keys incl. OpenRouter; trace truncated | none | 3 | 6/72; mean 4.0 h used | `agents/opencode/*`; `commit.sh:97-98` |
| GPT-5.4 High | gpt-5.4 | Codex CLI | high | default | default | default | common | codex; ChatGPT auth | none | 3 | 2/72; mean 2.1 h used | `codex_non_api_high/solve.sh:14` |

"No accuracy" = runs in the public index with `accuracy: null` (no final model or failed evaluation). These score the base model. The column cannot separate harness crashes from agent failures.

### Checklist answers
- **Budgets equal?** Yes for GPU, CPU, RAM, disk and time. Tokens are uncapped for all. Reasoning effort varies by entry (high / xhigh / max / default), which is disclosed on the site except for Opus 4.7 (S13).
- **Same harness?** No. Each entry uses its vendor CLI, or OpenCode for Gemini 3.1 Pro. The harness effect is measured only in old ablations (Epoch).
- **Settings at recommended or maximum level?** Mostly, but max-output is left at the CLI default for Anthropic entries while GLM and Kimi set 128k and 1M. Gemini 3.1 Pro runs at default effort on a non-native harness.
- **Same retry and refusal rules?** No. Fable 5 and 5.1 get another model's GPQA results (S1).
- **Silent model switch?** Yes, Fable 5.1 "fell back to Opus 5" (S1).
- **Non-voluntary termination rate?** Low in public data (0–12.5% of cells with no accuracy). Fable's GPQA refusals are the main case.
- **Re-runs and replacements?** Flagged v1.0 cells were rerun under v1.1 (old agents only). Fable cells were patched. The rule for which run counts is "latest run per cell" (`utils.py:362-395`), applied to all.
- **Same task version?** No. 80% of public cells of traced entries were run under v1.0-era prompts (S3), and verdicts mix judge models and prompts (S4).
- **Attempts per task and noise?** 2 or 3 runs per cell. The top gap (Fable 5.1 44.65±2.72 vs Opus 5.5 43.80±3.0) is inside the run-to-run SD.
- **Harness modern?** Yes: full shell, file editing, web, GPU, and an evaluate.py the agent can call.
- **Network?** Unrestricted in code. Benchmark test sets and the instruct weights for two of the four base models are already in the local HF cache, and `test_data.json` gives the test set with answers. Enforcement is entirely by the LLM judges.

## 4. Checked and fine

- Resources are identical across all `single_task*.sub` files. They differ only in container name, concurrency tags and node blacklists.
- The Python training and eval stack is the same in every agent container. The final evaluation runs in one container for all entries and uses fixed chat templates from the repo. Sandbox edits to `evaluate.py` or `templates/` therefore cannot change the score.
- The `--cleanenv` sandbox plus per-agent key allow-list works as described. No provider key leaks in except those listed.
- The majority computation itself is correct (per-field, ≥2 of 3). The aggregate formula reproduces all 19 published v1.2 scores (`work/setup/agg_check.py`).
- The judge codex config is reset before judging, so agent reasoning settings do not leak into the judge. The judge model and codex version are pinned.
- The time limit and the timer script are the same for all agents.
- Fable's GPQA substitution is disclosed on the leaderboard ("mixed GPQA").
- The contamination judge prompt correctly tells the judge that a clean n-gram result does not acquit, and to reconstruct the training data from the trace first.
- I did not redo Epoch's v1.1 findings (Opus 5 trace verdicts, BFCL).
