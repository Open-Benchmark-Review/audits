# streaming-etl-payments — Epoch scoring item: FAIL

**Task.** Build a CDC → 4 Iceberg tables + exactly-once Kafka alerts system and maximize the sustained input rate R* on a 1.25x ramp, under a fixed held-out fault plan. Any guarantee violation scores 0.

**Spec vs leaderboard.**
- The instruction (`instruction.md:6`, `CONTRACT.md:221`) gives task_reward = clip(log(R*/800)/log(69389/800)) = min(1, (k+1)/20). Full credit starts at step 19.
- The leaderboard uses the gap-halving `reward` toward step 24, with full credit only from step 23 (`tests/scoring.json`, `harbor_reward.py:17-23`).
- Agents were not told. Some explicitly stopped at 69k: sonnet a6 [511] said "beyond 69K since that's capped and unrewarded", and gpt-6-2-astra a4 [837] said "score is capped at ... full 69k".

**Recomputed from each attempt's R*:**

| model | leaderboard reward (rank) | instructed task_reward (rank) |
|---|---|---|
| claude-fable-5-2 | 0.838 (1) | 0.875 (2) |
| gpt-6-1-sol | 0.551 (2) | 0.938 (1) |
| claude-opus-5-5 | 0.538 (3) | 0.744 (5) |
| gpt-6-2-astra | 0.534 (4) | 0.750 (4) |
| gpt-6-astra | 0.507 (5) | 0.812 (3) |

The winner changes. Under task_reward the winner is also uncertain: bootstrap gives gpt-6-1-sol 0.44 and fable-5-2 0.27. Under `reward`, fable-5-2 is at 0.92.

**Other findings.**
- **Knife edge.** No trial ended at step 22: 13 trials sit at step 21 (0.708) and 9 at step 23 or higher (1.0). Under one fixed fault plan, a single level is worth 0.29.
- **Infra.** gpt-6-1-sol a2 died at 6.6 h of 16.5 h and was graded on its 3.6 h export (0.380).
- **Wholesale regrade (confirmed by Mercor, 2026-11-24).** 113/128 trials were regraded with grader 2.0.0 (Nov. 4-6), from the same submissions. Run-time `scoring.json` (Mercor): `normalized_capped`, full credit at step 19, "the grader's source delivered every step through step 19 and could not deliver step 20". The regrade fixed a Kafka stall after leader moves that capped every working submission, including Mercor's reference, at 0.65 (64 MiB segments, 4 replica fetchers); added `shard_producer_fast` (from 150,000 events/s, step 23) and input replication factor 2 so the grader can deliver the top steps; moved grading to 64 vCPU with a longer wall budget; and switched to the gap-halving reward bounded at step 24.
- **Exactly-once checks look sound.** Duplicate, unexpected and missing alerts are checked through a read_committed consumer (`audits.py:83-93`, `verifier.py:1715-1750`).
- **Held-out integrity.** The held-out seed (`tests/heldout.json`) and the alternative generator (`altgen`) are verifier-only. No leak. But the regrade's profile uses the dev kit's public generator (`"generator": "public"`, now required), while `CONTRACT.md:211` tells agents grading is "from a different generator implementation than the dev kit's" (30 of 128 traces show agents reading it). The leaderboard scores are therefore on the generator the agents developed against.
- **Top work is real.** The top attempts are substantial distributed-systems builds.
- **Unexplained zeros.** Zeros among top models (fable-5-2 a6, opus a4/a5, gpt-6-2-astra a3/a7, gpt-6-astra a7) come from gates whose cause is not visible in the traces.
