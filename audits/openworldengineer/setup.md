# Evaluation setup checklist: OpenWorldEngineer

Sources: the leaderboard site ([openworldengineer.mercor.com](https://openworldengineer.mercor.com)), the task
repository at `3c79d5eb`, the harness repository at `20b31dd1` (`docs/usage.md`, `docs/web-search.md`,
`docs/reproducing-openworldengineer.md`), and the trajectory index. "undisclosed" means we found no source.

## Common to all models

| Item | Setting | Source |
| --- | --- | --- |
| Harness | OpenWorld-harness (internal versions 0.3.1 and 0.3.2) on Harbor 0.23.0, run on Modal | harness `reproducing-openworldengineer.md`; site meta |
| Tools | `bash`, `submit`, `list_submissions`, `view_image` (vision models), `web_search`, `web_fetch` | traces (`tools`) |
| Web | Exa snapshot frozen at 2026-10-01; 50 searches and 100 fetches per attempt by default; no other network | harness `web-search.md`; index `run.search` |
| Time budget | Task's `[agent].timeout_sec`: 4 to 18 hours | each `task.toml` |
| Attempts | 8 per model per task | index `run.attempts` |
| Score feedback | None during the run; the newest recorded submission is graded once, afterwards | harness `usage.md` |
| Verifier | Separate container, no network, held-out cases; deterministic | repo README; `[verifier]` in each `task.toml` |
| Hardware | Per task: CPU sandboxes, H100 or B300 for GPU tasks | each `task.toml`; site task pages |
| Context | Compacted into a handoff summary near the limit; notes file survives | harness `usage.md` |
| Infrastructure failures | Documented as rerun or regraded, not counted; in the published data they are counted | harness `reproducing-openworldengineer.md`; index (`ended_by`, `regraded`) |
| Temperature, max output tokens, model snapshots | undisclosed | |

## Per model

| Model | Provider | Effort | Attempts | Non-standard endings (provider failure, sandbox death, error, stall) |
| --- | --- | --- | --- | --- |
| GPT-6.2 Astra | OpenAI | max | 208 | 8 (one ungraded, left out of its average) |
| Claude Fable 5.2 | Anthropic | max | 208 | 7 |
| GPT-6 Astra | OpenAI | max | 208 | 27 |
| Claude Opus 5.5 | Anthropic | max | 208 | 2 |
| GPT-6.1 Sol | OpenAI | max | 208 | 6 |
| Claude Sonnet 5.5 | Anthropic | max | 208 | 4 |
| Gemini 4 Carbon | Google | high | 208 | 28 |
| Claude Fable 5.1 | Anthropic | max | 208 | 4 |
| Gemini 4 Argon | Google | high | 208 | 9 |
| Kimi K3.1 | Moonshot AI | max | 208 | 1 |
| Muse Wonder 1.0 | Meta | max | 208 | 3 |
| DeepSeek V4.1 Flash | DeepSeek | max | 208 | 1 |
| GLM-5.3 | Z.ai | max | 208 | 2 |
| Grok 4.7 | xAI | xhigh | 208 | 30 |
| Beam 1.0 | Reflection AI | max | 208 | 0 |
| Inkling | Thinking Machines | max | 208 | 0 |

Effort is the level the trajectory index lists for each model. "Some models needed more options than these, which
the leaderboard passed per model" (gateway settings, provider headers); those are undisclosed.
