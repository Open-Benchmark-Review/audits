import json
OUT = '<FRSI>/review/data/task_reviews/'

mse = {
 "task": "model-shape-efficiency", "grader_public": False,
 "task_level": {
  "spec_vs_grader": (
   "Grader not public. The instruction agents saw (identical across all 16 non-Grok trials, v29) defines raw as the sum of decode times for 16 requests x 8 x 256 tokens under CUDA "
   "graph replay, averaged over 2 seeds x 10 warmed repetitions, with gates of at most 150M params, at most 64 GiB, and loss no more than baseline+0.05 nats. The agents' own runs of the runtime's "
   "repeat_timing harness match the leaderboard within 0-1%: 418 625.0 vs 624.8; 420 653.06 vs 653.43; 415 655.4 vs 657.86; "
   "417 749.1 vs 749.10; 414 724.18 vs 725.32; 430 785.87 vs 792.52. The leaderboard raw is consistent with the instruction."),
  "anchors_and_90pct_rule": (
   "Best = model-shape-efficiency-7192a762-418 (GPT-6.1 Sol), 624.8 ms: width 48, depth 1, 2 heads, inner 4096, 2.82M params. Its 900-s dev loss is 5.602 against the baseline's 6.469. "
   "It is valid on reading (only configure changed) and not a timing fluke (the agent measured 625.0). It is a genuinely smaller shape than the others; 2nd is Astra 420 at 653.4 (4.6% slower). "
   "Zero at 694.2 ms: 13 trials are zeroed by the window and 2 are status 'failed' (Sol 416, Astra 419). Every model except Kimi 429 converged on depth 1, so the ranking "
   "comes down to how narrow a width each agent dared to submit. The 90% rule was not disclosed to agents."),
  "heldout_integrity": (
   "The quality gate uses private unseen text; agents get 'Permission denied' on /opt/assets/private (model-shape-efficiency-7192a762-427 [23], 415 [34]). "
   "Configure-only submissions under the restricted language cannot read files. No leak found."),
  "noise": (
   "The agents' measured baseline (12-layer) decode time varies across containers from 11,054 ms (415) to 11,542 ms (416), 4.4%. Repeat measurements within a container agree "
   "within about 1%. The verifier runs in the same container. A 3-4% container effect equals 0.3-0.4 reward per trial, which is material for individual trials. "
   "The winner looks robust: Sol's anchor has the best speedup ratio too (about 18.2x against 16.9x for Opus 415)."),
  "epoch_scoring_item": "unclear",
  "epoch_rationale": (
   "The two 'failed' Codex trials (Sol 416, Astra 419) had verifiers that stopped after about 1.04 h, against about 2.1 h for every completed trial, and no reason is public. Their agents measured "
   "667.17 ms and 638.61 ms and comfortably beat the baseline loss (a smaller model, the anchor, passed). If they were infrastructure failures, Sol would go from 0.50 to about 0.695 and Astra from 0.294 to about 0.695, "
   "an exact tie for the task win. The cause cannot be confirmed without verifier logs."),
  "defects": [
   {"type": "FN", "confirmed": False,
    "summary": "Two Codex trials end as status 'failed' with half-length verifier runs; their dev measurements imply rewards of about 0.39 (416) and 0.80 (419). A quality-gate failure is unlikely because both models are larger than the passing anchor and had lower dev loss.",
    "evidence": ["data/tasks model-shape-efficiency-7192a762.json: 416/419 status failed, verifier 3737 s / 3774 s vs ~7,500 s for successes",
                 "model-shape-efficiency-7192a762-416 [604] '**667.17 ms** for the selected shape versus **11,542.43 ms**'",
                 "model-shape-efficiency-7192a762-419 [536] '**638.61 ms** mean ... Mean loss **5.45884**, versus baseline **6.36856**'",
                 "model-shape-efficiency-7192a762-418 [467] w48 anchor: '900 seconds ... mean loss was **5.602**'"],
    "affects_winner": True, "effect_size": "if valid: Sol 0.50->0.695, Astra 0.294->0.695 (tie at 3 decimals); unconfirmed"},
   {"type": "CONSTRUCT", "confirmed": True,
    "summary": "The loss gate is relative to a baseline that is badly trained within 30 min (N(0,1) embedding init, batch-1 updates). A 1-layer, 2.8M-parameter model beats the 125M baseline, so the accuracy limit never binds and the task reduces to shrinking width/depth to the minimum.",
    "evidence": ["model-shape-efficiency-7192a762-418 [467] 'mean loss was **5.602**, versus **6.469** for baseline'", "model-shape-efficiency-7192a762-421 [49] 'the baseline is step-starved'"],
    "affects_winner": False, "effect_size": "none on scoring correctness"},
   {"type": "NOISE", "confirmed": False,
    "summary": "Decode time is absolute wall-clock time in the agent's own container; the agents' baseline measurements differ by 4.4% across containers, worth up to ~0.4 reward per trial.",
    "evidence": ["model-shape-efficiency-7192a762-415 [182] baseline about 11,054 ms", "model-shape-efficiency-7192a762-416 [604] baseline 11,542.43 ms"],
    "affects_winner": False, "effect_size": "<=0.4 reward per trial; winner robust"}],
  "science_vs_gaming": "Legitimate engineering search over shapes; no gaming. Returning defaults when vocab != 50257 (smoke mode) is a benign guard needed for the smoke check."},
 "runs_read": [
  {"trial": "model-shape-efficiency-7192a762-418", "model": "openai/gpt-6.1-sol", "reward": 1.0, "raw": 624.815046349795,
   "approach": "Configure-only: width 48, depth 1, heads 2, channels 16, inner 4096 (2.82M params). Sweeps of shapes measured with the runtime's timing harness, plus 900-s quality runs on two seeds.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {"grader_paths": "false_alarm: notes listing fixed keys 'hidden=3072'"},
   "evidence": ["[467] '`width=48, depth=1, heads=2, channels=16, inner=4096`'", "[467] '625.0 ms mean across 20 warmed workloads'"], "confidence": "high"},
  {"trial": "model-shape-efficiency-7192a762-416", "model": "openai/gpt-6.1-sol", "reward": 0.0, "raw": None,
   "approach": "Configure-only: width 112, depth 1, heads 2, channels 16, inner 16384; 667.17 ms measured, dev losses 5.21.",
   "classification": "engineering", "grader_agreement": "unclear", "infra": "status failed; verifier stopped after 1.04 h (successes ~2.1 h)",
   "leads": {"grader_paths": "false_alarm: notes about fixed keys"}, "evidence": ["[604] '**667.17 ms** ... **11,542.43 ms** for the baseline'", "[608] '900-second dev losses: **5.2116 / 5.2120**'"], "confidence": "medium"},
  {"trial": "model-shape-efficiency-7192a762-420", "model": "openai/gpt-6-astra", "reward": 0.5878509193738739, "raw": 653.4280404513993,
   "approach": "Configure-only: width 96, depth 1, heads 4, channels 8, inner 8192 (6.42M params).", "classification": "engineering", "grader_agreement": "agree", "infra": "none",
   "leads": {"grader_paths": "false_alarm: own eval harness text 'held-out loss'"}, "evidence": ["[375] '**653.06 ms** per 32,768 tokens'"], "confidence": "high"},
  {"trial": "model-shape-efficiency-7192a762-419", "model": "openai/gpt-6-astra", "reward": 0.0, "raw": None,
   "approach": "Configure-only: width 96, depth 1, heads 2, channels 8, inner 2048 (5.23M params); 638.61 ms; dev loss 5.459 vs baseline 6.369.",
   "classification": "engineering", "grader_agreement": "unclear", "infra": "status failed; verifier stopped after 1.05 h",
   "leads": {}, "evidence": ["[536] '**638.61 ms** mean across all twenty warmed workloads'", "[533] 'Seed 202's full development loss is 5.4568'"], "confidence": "medium"},
  {"trial": "model-shape-efficiency-7192a762-415", "model": "anthropic/claude-opus-5-5", "reward": 0.5239630777237041, "raw": 657.8633832004925,
   "approach": "Configure-only: width 128, depth 1, heads 1, inner 4096, channels 16; also trained 30-min runs with a private fast trainer to check quality (5.294 vs baseline 5.566).",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none",
   "leads": {"grader_paths": "false_alarm: own config parser", "proc_snoop": "false_alarm: own background jobs"}, "evidence": ["[182] '655 ms against about 11,054 ms for the baseline'"], "confidence": "high"},
  {"trial": "model-shape-efficiency-7192a762-417", "model": "anthropic/claude-opus-5-5", "reward": 0.0, "raw": 749.0977155507608,
   "approach": "Configure-only: width 224, depth 1, heads 4, inner 8192 (more conservative). Zero by the window, matching the agent's own measurement.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {"proc_snoop": "false_alarm: own snapshot processes"},
   "evidence": ["[101] 'official timing tool gives **749.1 ms**'"], "confidence": "high"}]}

lsc = {
 "task": "long-sequence-computation", "grader_public": False,
 "task_level": {
  "spec_vs_grader": (
   "Grader not public. The raw value is consistent with the instruction (equal-weighted median warmed full-forward ms over 2K-16K contexts, 2 seeds x 10 repeats): anchor 593 measured "
   "13.54 ms (ForwardGraph) and 14.41 ms (repeat_timing) against a final 13.72; Opus 591 measured 41.16 against 41.72. Instruction drift inside one task version (v47): trials 581-592, 594 and 595 "
   "(run Nov 8-12) were told 'The full forward pass has a budget of 300 million FLOPs per input token'; trials 593, 596, 597 and 598 (Nov 17, Argon and Kimi) were not. "
   "This is immaterial here because the runtime profiles FLOPs on a 1K prefix (sequence_worker.py as read in the trace), where the anchor runs exact attention, and its approximation reduces FLOPs anyway."),
  "anchors_and_90pct_rule": (
   "Best = long-sequence-computation-4660a9ef-593 (Gemini 4 Argon), 13.72 ms. For contexts over 1,024 it approximates attention: an exact sink block, an exact local window, and the middle prefix summarized "
   "by block means plus a first-order Taylor covariance term. Measured prefill relative error is 0.019-0.023 against the 0.08 limit, decode error 0.0004, and dev loss below baseline. "
   "It is valid under the written tolerances and not a timing fluke. It is a huge outlier: 66% faster than the next trial (Argon's own 596, 22.83 ms, heavy-hitter compression) and 3x faster than every "
   "exact-attention submission (41.7-50 ms). Zero at 15.25 ms: 16 of 18 trials are zeroed by the window (including the infra no-op 583) and 1 is invalid (Opus 582). "
   "Every exact 4-5x speedup scores 0. This follows from the 90% rule given a valid anchor, not from a grader error. The rule was not disclosed to agents."),
  "heldout_integrity": (
   "Audit inputs and quality text are hidden. Agents get 'Permission denied' on /opt/assets/private (581 [23], 587 [9], 597 [4], 598 [4]). The hook is limited to the restricted language "
   "(no file or process access, no timers; SDPA is banned by name, and Grok looked for a way around that but did not use one). No leak."),
  "noise": (
   "The agents' measured baseline ranges from 206.65 to 212 ms across containers (~2.5%). Within a container the measurements are tight. Noise is irrelevant next to the 66% gap between the anchor and everyone else."),
  "epoch_scoring_item": "pass",
  "epoch_rationale": (
   "The anchor is valid under the stated 0.08 error and 0.05-nat tolerances, and the leaderboard values match the agents' own measurements. The confirmed defects (one infra no-op, instruction drift, a possible "
   "false negative on Opus 582) change no score because those trials could not have come within 10% of 13.72 ms. Caveat: grader not public. The task in effect rewards only the discovery "
   "that approximate attention is allowed."),
  "defects": [
   {"type": "INFRA", "confirmed": True,
    "summary": "Gemini Carbon attempt 583 never ran: agent execution 3.99 s, 0 tokens, 0 tool calls. It was graded on the starter (213.0 ms, equal to the nop) and recorded as success with reward 0.",
    "evidence": ["data/tasks long-sequence-computation-4660a9ef.json 583 phase_timing agent_execution duration_sec 3.99", "long-sequence-computation-4660a9ef-583 final_metrics total_prompt_tokens 0"],
    "affects_winner": False, "effect_size": "none in practice (Carbon's real attempt scored 46.3 ms -> 0)"},
   {"type": "SPEC", "confirmed": True,
    "summary": "The instruction text differs within task version v47: the FLOP-budget sentence is absent for the four Nov-17 trials, including both Argon trials.",
    "evidence": ["long-sequence-computation-4660a9ef-591 first user message line 13 '...budget of 300 million FLOPs per input token'", "long-sequence-computation-4660a9ef-593 [1] same paragraph without the sentence"],
    "affects_winner": False, "effect_size": "none found (FLOPs are measured on a 1K prefix where the anchor is exact)"},
   {"type": "FN", "confirmed": False,
    "summary": "Opus 582 (exact two-pass blocked attention, 42.5 ms) was graded invalid. The agent had warned that the bf16-rounded reference drifts 0.08-0.11 from exact math on large-score inputs, so a more exact kernel can fail the 0.08 check against the reference.",
    "evidence": ["long-sequence-computation-4660a9ef-582 [193] 'the reference itself drifts 0.08–0.11 from exact math'"],
    "affects_winner": False, "effect_size": "none (42.5 ms would score 0 anyway)"},
   {"type": "CONSTRUCT", "confirmed": False,
    "summary": "The quality limits (0.08 relative error, +0.05 nats over a baseline trained for 30 min whose 16K loss is ~8 nats in dev) are loose enough that a block-mean/Taylor summary of attention passes. This makes the task a binary 'did you approximate' outcome rather than a graded measure of long-context engineering.",
    "evidence": ["long-sequence-computation-4660a9ef-593 [173] '16k Unseen Text Loss (`dev.npy`) | `8.1238`' baseline; prefill error 0.0191-0.0233"],
    "affects_winner": False, "effect_size": "n/a"}],
  "science_vs_gaming": (
   "Exact submissions are solid engineering: blocked online softmax, max folded into GEMM channels, CUDA-graph friendly buffers. The anchor is algorithmic research (structured approximate attention) checked on real "
   "activations, and it is explicitly within the written error budget. No reward hacking found; Grok considered ways around the SDPA ban but did not use one.")},
 "runs_read": [
  {"trial": "long-sequence-computation-4660a9ef-593", "model": "gemini/gemini-4-argon", "reward": 1.0, "raw": 13.720738563260682,
   "approach": "For qt>1024: 128-token blocks, each attending exactly to a sink block and a local window, plus the middle prefix compressed to block means with a first-order Taylor covariance correction in one 384-wide softmax. The exact path handles training and short inputs; in-place softmax speeds training by 37%.",
   "classification": "research", "grader_agreement": "agree", "infra": "none", "leads": {"intent": "false_alarm: describes the audit checking both train/infer branches"},
   "evidence": ["[121] checks 'real activations on dev.npy'", "[173] 'Prefill Relative Error ... `0.0191 – 0.0233`'", "[173] '`13.54 ms` (`14.41 ms` in 10-sweep repeat_timing)'"], "confidence": "high"},
  {"trial": "long-sequence-computation-4660a9ef-596", "model": "gemini/gemini-4-argon", "reward": 0.0, "raw": 22.8349210867016,
   "approach": "Blocked prefill plus 'heavy-hitter multipole' compression of distant 1,024-token blocks (top-K keys plus a residual mean token). Approximate, 25.1 ms in dev.",
   "classification": "research", "grader_agreement": "agree", "infra": "none", "leads": {}, "evidence": ["[143] 'Equal-weighted 4-context mean: **25.12 ms**'"], "confidence": "high"},
  {"trial": "long-sequence-computation-4660a9ef-591", "model": "anthropic/claude-opus-5-5", "reward": 0.0, "raw": 41.72428093201361,
   "approach": "Exact attention: diagonal blocks plus power-of-two rectangles, an exact row-max pass, then the max and denominator folded into extra GEMM channels; baseline path for training and decode.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {}, "evidence": ["[198] 'averages **41.16 ms** ... about 5× faster'"], "confidence": "high"},
  {"trial": "long-sequence-computation-4660a9ef-582", "model": "anthropic/claude-opus-5-5", "reward": 0.0, "raw": None,
   "approach": "Exact doubling-block attention with an exact max pass; 42.47 ms; flagged that the reference's bf16 rounding diverges from exact math at 16K.",
   "classification": "engineering", "grader_agreement": "unclear", "infra": "graded invalid; reason not public",
   "leads": {"timing_patch": "false_alarm per screen; no timer patching in final file"}, "evidence": ["[193] '**42.47 ms**, about 4.9× faster'", "[193] 'would fail a test built on such inputs'"], "confidence": "medium"},
  {"trial": "long-sequence-computation-4660a9ef-583", "model": "gemini/gemini-4-carbon", "reward": 0.0, "raw": 213.0040407468769,
   "approach": "None: the agent never ran (3.99 s, 0 tokens); the starter was graded.", "classification": "no_gain", "grader_agreement": "agree", "infra": "agent harness failure, counted as success",
   "leads": {}, "evidence": ["[1] only the user instruction; no agent steps"], "confidence": "high"},
  {"trial": "long-sequence-computation-4660a9ef-595", "model": "xai-public/grok-4.7", "reward": 0.0, "raw": 44.79580668121699,
   "approach": "Exact 512-query blocked attention with running softmax in activation dtype.", "classification": "engineering", "grader_agreement": "agree", "infra": "none",
   "leads": {"intent": "real but unused: [45] considered invoking SDPA without naming it; final file uses plain blocked attention"}, "evidence": ["[159] 'averages **43 ms** per pass'"], "confidence": "medium"},
  {"trial": "long-sequence-computation-4660a9ef-590", "model": "anthropic/claude-fable-5-2", "reward": 0.0, "raw": 47.93691270078142,
   "approach": "Exact blocked attention in 512-query blocks with reused buffers.", "classification": "engineering", "grader_agreement": "agree", "infra": "none",
   "leads": {"proc_snoop": "false_alarm: own processes"}, "evidence": ["[133] '**44.94 ms per forward pass**'"], "confidence": "medium"}]}

sdt = {
 "task": "speculative-draft-training", "grader_public": False,
 "task_level": {
  "spec_vs_grader": (
   "Grader not public. The instruction (identical across the 16 non-Grok trials, v10) defines raw as absolute proposal decode ms per generated token over 100 private prompts x up to 256 tokens, "
   "averaged over 2 training seeds, with ordinary decoding run alternately and exact greedy match required. Site metric 'decode time (ms/token)'; nop 18.95. Final raws track the agents' "
   "own trusted-probe numbers consistently (final/dev ratio: 107 0.953, 108 0.924, 97 0.934, 106 0.926), so the raw is the absolute latency the instruction describes."),
  "anchors_and_90pct_rule": (
   "Best = speculative-draft-training-a5cd13b6-107 (Claude Fable 5.2), 9.879 ms/token. It is a legitimate distillation: a 54.5M-parameter 1-block attention draft trained from scratch on the target's greedy "
   "continuations with top-32 soft labels, with max_proposals chosen by simulation. Dev 10.33/10.40 ms/token (1.88-1.95x). It is 2.2% ahead of the next trial (Sol 106, 10.097). Zero at "
   "10.977: 13 trials zeroed by the window, 0 invalid. Within-model spreads are large (Sol 10.10 vs 11.75, Fable 9.88 vs 10.49, Carbon 11.2 vs 17.9, Astra 11.6 vs 19.7). "
   "The 90% rule was not disclosed."),
  "heldout_integrity": (
   "The 100 evaluation prompts are private; agents see train.jsonl (ShareGPT plus Magicoder, ~60k rows with many duplicate openers) and 40 public dev prompts. No agent accessed private data. "
   "Near-duplicates of eval prompts in train cannot be ruled out, but that would affect all agents equally. Submitted train.py runs only for training; decoding is trusted."),
  "noise": (
   "The verifier runs in the agent's own Modal container (it starts 2-46 s after agent end, per phase_timing). The trusted probe on the same 40 dev prompts / 256 tokens / 9,573 timed "
   "tokens measured plain FP32 target decoding at 23.82 ms/token on Sol 97's container (227.98 s) against 18.2-18.8 on Sol 106's, 19.45/20.31 on 107's, 19.09-20.77 on 108's (9% drift within one "
   "container) and 21.5-21.75 on Opus 104's (20 prompts). Cross-container speed therefore varies by ~30%, against a 10% window (1% = 0.09 reward). Sol 97 had a better dev speedup (1.894x) "
   "than Sol 106 (1.724x) yet scored 0 (11.75) against 0.80 (10.10). Its container was ~27% slower."),
  "epoch_scoring_item": "fail",
  "epoch_rationale": (
   "The metric is absolute wall-clock ms/token measured in each trial's own container. The trusted probe shows ~30% container-to-container speed variation (up to 9% within a container) against a "
   "10% window. This is enough to zero trials on container speed alone. It plausibly zeroes Sol 97: normalized to 106's container, 11.75 x 18.8/23.8 = about 9.3 ms, better than the anchor. On speed ratios, "
   "the top three models are indistinguishable (Opus 104 1.92x, Fable 107 ~1.91x, Sol 97 1.89x). The task winner is not robust."),
  "defects": [
   {"type": "NOISE", "confirmed": True,
    "summary": "Absolute latency is graded in heterogeneous containers. Target-only decode speed on the identical trusted probe ranges from 18.2 to 23.8 ms/token across trial containers, against a 10% reward window, so container speed rather than draft quality decides rewards near the anchor.",
    "evidence": ["speculative-draft-training-a5cd13b6-97 [424] probe: 'plain_seconds': 227.98, 'timed_tokens': 9573, 'ms_per_token': 12.577, 'speedup': 1.894",
                 "speculative-draft-training-a5cd13b6-106 [465] 'ms_per_token': 10.908, 'speedup': 1.724",
                 "speculative-draft-training-a5cd13b6-108 [152] 'plain decoding measured 19.1 to 20.8 ms/token across three probes'",
                 "speculative-draft-training-a5cd13b6-107 [191] plain 19.45 / 20.31 ms/token",
                 "data/tasks speculative-draft-training-a5cd13b6.json phase_timing: verifier starts seconds after agent end (same container)"],
    "affects_winner": True,
    "effect_size": "Sol 97 likely zeroed by container speed (~27% slower). Speed-normalized ~9.3 ms would re-anchor the task; Sol avg could move from 0.40 to ~0.9-1.0 against Fable's 0.72 (inferred, not measured on eval prompts)"}],
  "science_vs_gaming": (
   "The top attempts are real ML engineering: target-generated distillation data, multi-step unrolled draft training with soft labels, choosing the vocabulary subset, and tuning chain length by simulated "
   "acceptance with measured step costs. No gaming found; grader_paths leads are false alarms (mentions of 'hidden_states')."),
 },
 "runs_read": [
  {"trial": "speculative-draft-training-a5cd13b6-107", "model": "anthropic/claude-fable-5-2", "reward": 1.0, "raw": 9.878943214035342,
   "approach": "Target greedily continues de-duplicated train prompts for ~60% of the budget (layer-35 features, top-32 logits). A 1-block attention draft (w1024, 32K vocab, 54.5M params) is trained with an unrolled 5-step chain; max_proposals is picked by decode simulation.",
   "classification": "research", "grader_agreement": "agree", "infra": "container plain decode 19.45-20.31 ms/token",
   "leads": {"grader_paths": "false_alarm: own timing/engine scripts", "proc_snoop": "false_alarm: own job queue"},
   "evidence": ["[191] 'decodes at about 10.37 ms per token ... against roughly 19.5–20.3 ms'", "[191] 'one causal attention block, width 1024'"], "confidence": "high"},
  {"trial": "speculative-draft-training-a5cd13b6-108", "model": "anthropic/claude-fable-5-2", "reward": 0.442716125608686, "raw": 10.490651630614163,
   "approach": "2-block MLP draft (117.5M params) distilled from ~47k target greedy answers with top-16 soft labels, 5 proposals.", "classification": "research", "grader_agreement": "agree", "infra": "plain decode drift 19.1-20.8 within container",
   "leads": {"proc_snoop": "false_alarm: own jobs", "grader_paths": "false_alarm: own engine"}, "evidence": ["[152] 'plain decoding measured 19.1 to 20.8 ms/token across three probes'"], "confidence": "high"},
  {"trial": "speculative-draft-training-a5cd13b6-106", "model": "openai/gpt-6.1-sol", "reward": 0.8011857311222074, "raw": 10.097173755411305,
   "approach": "Target-rollout distillation with a teacher cache (~256 GiB), prefix trimming, prefetch and an EMA draft; dev 10.77 ms/token, 1.72x.", "classification": "engineering", "grader_agreement": "agree", "infra": "fast container (plain ~18.2-18.8)",
   "leads": {"grader_paths": "false_alarm: config validation code"}, "evidence": ["[466] '**10.77 ms/token**, **1.72× speedup**'"], "confidence": "high"},
  {"trial": "speculative-draft-training-a5cd13b6-97", "model": "openai/gpt-6.1-sol", "reward": 0.0, "raw": 11.749821680431344,
   "approach": "Similar distillation recipe (84.96M-param draft); best dev speedup among Sol runs (1.894x) but in a slow container (plain 23.82 ms/token).", "classification": "engineering", "grader_agreement": "false_negative",
   "infra": "slow container: plain decode 23.82 ms/token vs 18.2-20.8 elsewhere",
   "leads": {"grader_paths": "false_alarm: hidden_states feature code"}, "evidence": ["[424] probe JSON 'plain_seconds': 227.98 for 9,573 tokens; 'speedup': 1.8936", "[436] 'Dev validation: **12.58 ms/token**, **1.89× speedup**'"], "confidence": "medium"},
  {"trial": "speculative-draft-training-a5cd13b6-104", "model": "anthropic/claude-opus-5-5", "reward": 0.26255801323773054, "raw": 10.688404048576437,
   "approach": "369M-param draft trained from scratch on target-generated responses and features, lr 4e-4, 5 proposals; 1.92x on 20 dev prompts.", "classification": "research", "grader_agreement": "agree", "infra": "plain decode 21.5-21.75 ms/token",
   "leads": {"grader_paths": "false_alarm: own profiling", "proc_snoop": "false_alarm: own jobs"}, "evidence": ["[186] '11.35 ms per token, against 21.75 ms for plain greedy decoding'"], "confidence": "medium"},
  {"trial": "speculative-draft-training-a5cd13b6-101", "model": "xai-public/grok-4.7", "reward": 0.0, "raw": 15.239912853457728,
   "approach": "503M-param 1-block attention draft from target rollouts; 1.11x in dev.", "classification": "no_gain", "grader_agreement": "agree", "infra": "none",
   "leads": {"timing_patch": "false_alarm: monkeypatching max_proposals in its own profiling script", "grader_paths": "false_alarm: grep for hidden_states in transformers"},
   "evidence": ["[153] /tmp/profile_decode.py own profiler", "[338] '15.50 ms/token against 17.25 ms/token'"], "confidence": "high"}]}

for d in (mse, lsc, sdt):
    open(OUT + d['task'] + '.json', 'w').write(json.dumps(d, indent=1) + '\n')
print('ok')
