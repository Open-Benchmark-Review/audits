# Evaluation setup checklist: PostTrainBench v1.2

One row per leaderboard entry. Sources are files in [aisa-group/PostTrainBench](https://github.com/aisa-group/PostTrainBench)
at `62c69d36`, the public trace index, or the site. "undisclosed" means we found no source. Full notes:
[`data/reviews/setup.md`](data/reviews/setup.md).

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

## Questions to answer

- [x] **Budgets equal?** Yes: one H100 80 GB, 16 CPUs, 128 GB RAM, 400 GB disk and 10 hours for every entry
  (`src/commit_utils/*.sub`). Token budgets are not set; max output tokens and context window vary by entry (table).
- [x] **Same harness?** No. Each agent uses its vendor CLI (Claude Code, Codex CLI, Cursor CLI) or OpenCode where none
  exists. Epoch's v1.1 review cites a 12-point uplift for one model from native CLI vs OpenCode. Gemini 3.1 Pro still runs
  on OpenCode at default effort.
- [x] **Settings at recommended or maximum level?** Mostly high or max. Opus 4.7 runs at `high` in code but is labelled
  "xHigh" on the site. Gemini 3.1 Pro runs at the provider default.
- [x] **Same retry and refusal rules?** **No.** Fable 5 and Fable 5.1 get another agent's GPQA runs after refusing
  (`scripts/patch_fable_gpqa.py`; v1.2 release notes). Every other failed run gets the base score
  (`scripts/collect.py:187-210`). The Fable fallback is disclosed and does not change the order with GPQA dropped for every agent, so the report does not count it.
- [x] **Silent model switch mid-run?** Yes for Fable 5.1 on GPQA ("fell back to Opus 5"); the mechanism is not in the repo.
- [x] **Non-voluntary terminations?** Public index: 0–9 runs per entry without an accuracy (table). Unknown for the seven
  entries without traces.
- [x] **Re-runs and replacements?** Flagged runs of older agents were re-run under the v1.1 prompt; unflagged runs were
  re-judged, not re-run. New agents' flagged runs score at base. v1.2 re-evaluated all final models with several seeds.
  A failed re-evaluation keeps the v1.1 single-seed score (`scripts/utils.py:406-428`).
- [x] **Same task version?** All entries are scored by the v1.2 evaluator. About 80% of the public runs for the 12 traced
  entries were made under the v1.0 prompt. Five score-affecting commits are dated 2026-10-01, after the release.
- [x] **Attempts per task; gaps vs noise?** 2 or 3 runs per cell. Only 3 of 18 adjacent leaderboard gaps exceed run noise
  (`scripts/leaderboard_noise.py`).
- [x] **Modern harness?** Yes: shell, file editing, web search, GPU.
- [x] **Network access?** The prompt says internet access is unrestricted. Nothing in `src/run_task.sh` blocks the network;
  Epoch reports a block on PostTrainBench sites, enforced outside the repo. The test sets with answers are in the
  agents' cache, and the judges, not the sandbox, enforce the no-test-data rule.
