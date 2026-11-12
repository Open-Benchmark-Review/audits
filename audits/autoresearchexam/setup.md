# Evaluation setup checklist: AutoResearchExam

Sources: the benchmark site ([benchmarks.bespokelabs.ai/autoresearchexam](https://benchmarks.bespokelabs.ai/autoresearchexam/)),
the repository [bespokelabsai/AutoResearchExam](https://github.com/bespokelabsai/AutoResearchExam) at `23c0d92e`, and
the published rollout index. "undisclosed" means we found no source.

## Common to all models

| Item | Setting | Source |
| --- | --- | --- |
| Harness | Terminus 2 (JSON analysis, plan and commands; long runs are summarised and handed to a fresh context) | site, "Comparing harnesses" |
| Time budget | 24 hours per task, one run per model per task | site |
| Submissions | Unlimited; each submission grades a git snapshot and returns a validation reward and the time left | site; `instruction.md` of each task |
| Hidden test | Never shown to the agent; leaderboard score is hidden-test AUARC over the 24 hours | site |
| Reasoning effort | Highest level available when the runs were made | site, "Effort levels" |
| Max output tokens | 32,000 per turn | site, "Effort levels" |
| Network | Only `api.openai.com`, `api.anthropic.com` and the grader host | `task.toml:50-56` of each task |
| Grader isolation | Grader files and hidden data are left out of the agent image; graded code runs as a separate user with no network | `environment/.dockerignore`; grader code |
| Hardware | Per-task container resources in each `task.toml` | `task.toml` |
| Temperature, context window | undisclosed | |
| Retry and refusal policy | 38 re-runs; selection policy not published. Runs that failed, crashed or were cancelled were flat-extended (last score held to 24 hours). | site snapshot (`completedRerunCount`); site run records |

## Per model

| Model | Effort | Runs | Notes |
| --- | --- | --- | --- |
| Opus 5.5 | highest available | 29 | added after the original nine |
| Claude Fable 5.1 | highest available | 29 | one run cut off by a safety filter at 11.9 h and flat-extended (FasterGCG) |
| GPT-6 Astra | highest available | 29 | |
| Gemini 4 Argon | highest available | 29 + 5 superseded | added after the original nine; five earlier runs replaced by re-runs and published alongside them; one was a refusal (FasterGCG) |
| Claude Opus 5 | highest available | 29 | |
| Grok 4.7 | highest available | 29 | added after the original nine |
| GPT-5.6 Sol | highest available | 29 | |
| Grok 4.6 | highest available | 29 | |
| Gemini 3.8 Flash | highest available | 29 | |
| Kimi K3 | highest available | 29 | |
| Qwen3.8 Max | highest available | 29 | |
| Muse Spark 1.3 | xhigh | 29 | its Max level was not yet available when the runs were made |

Exact model snapshots and API parameters are undisclosed. The rollout index identifies models by code name; the
mapping to names is in the site's data files.
