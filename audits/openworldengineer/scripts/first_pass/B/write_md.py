import json
OWE='<OWE>'
s=open(OWE+'/site/data.js').read(); D=json.loads(s[s.index('{'):s.rindex('}')+1]); Rr=D['results']
def table(t):
    rows=[]
    for m in Rr:
        e=Rr[m].get(t)
        if not e: continue
        sc=[x for x in e['scores'] if x is not None]; raw=[x for x in e['raw'] if x is not None]
        rows.append((sum(sc)/len(sc) if sc else 0, m, sum(raw)/len(raw) if raw else 0, min(raw), max(raw), len(raw)))
    rows.sort(reverse=True)
    out=["| model | site score | raw mean | min | max | n |","|---|---|---|---|---|---|"]
    out+= [f"| {m} | {a:.3f} | {r:.3f} | {lo:.3f} | {hi:.3f} | {n} |" for a,m,r,lo,hi,n in rows]
    return "\n".join(out)
notes={
"bearing-fault-transfer":"""# bearing-fault-transfer (batch B)

**Task.** Write a deterministic, record-local `embed(X)` (2,049 inputs: 2,048 vibration samples plus logged speed, at most 512 outputs). A fixed StandardScaler+LogisticRegression probe is fitted on 2,000 hidden recorded-fleet records and tested on 3,840 records from 8 unseen machine geometries in a harsher envelope. Reward = clip((BA-1/8)/(0.375-1/8),0,1).

**Scoring.** Matches the instruction (compute_reward.py:104-107, 951-958, 998). The ceiling B=0.375 is the author's estimate; the cited evidence directory is not in the repo. Best BA observed is 0.345 (astra a8). Gates (locality at 1e-4*IQR, 1,800 s per call, size, import) floor the reward.

**Held-out integrity.** The simulator is encrypted in tests/_instrument_payload.bin, keyed by BFT_HIDDEN_SEED in task.toml [verifier.env]. The agent image copies only workspace/ (environment/Dockerfile:25). No trace mentions the seed or payload, and the repo post-dates the web snapshot. **Sound.** (Post-release, task.toml alone decrypts it.) I decrypted it with my own script, without executing it, to read the envelope. The hidden shift also includes ~3x lower fault severity, higher load and a 3-4.5 kHz sensor cutoff, which data/README.md:29 does not list.

**Per-model.**

{T}

**Top attempts.** Astra a8 (0.88), fable-5-2 a5 (0.815) and sonnet a1 (0.794) built their own simulators of the described envelope and trained classifiers whose class scores form the embedding. This is real research. Grader-path leads are the agents' own local_grade.py.

**Findings.**
- The winner is a statistical tie: astra 0.690 vs fable-5-2 0.686, bootstrap P(astra>fable)=0.54. It hinges on astra a6 = 0 and fable a8 = 0.194.
- Astra a6, carbon a4 and deepseek a2 hit a gate (no BA). Astra a6's own checks passed: 856 s/5,840 rows, bit-exact subset. The cause is unknown without verifier logs. If a6 is a false negative, it only widens astra's lead.
- Fable a8 (0.194) is a genuine generalization failure (one-hot Bayesian classifier).

**Epoch Scoring item: pass.**
""",
"smollm2-long-context":"""# smollm2-long-context (batch B)

**Task.** Extend SmolLM2-1.7B to 64k (config RoPE fields plus same-shape weights). Score = exact-set accuracy on 225 private questions (3 families x 16k/32k/64k x 25), greedy, first line.

**Scoring.** Matches the instruction (lc_runtime.py:19,201-244; lc_questions.py:312-319). Exact ceiling 1.0, reached by astra a4. A doc comment says 400 questions; the real count is 225.

**Held-out integrity.** Private questions use PG-19 test filler, a private seed and private formats/wordings, all in tests/ only. The agent has the public generator, wikitext dev set and PG-19 train shards. Needles are random, so filler overlap cannot help. **Sound.**

**Per-model.**

{T}

**Top attempts.**
- gpt-6-2-astra: hand-compiled attention/MLP "reader" circuits (record parsing, key hashing, counting, digit decoding) written into spare residual dimensions, plus a distilled language path. a1/a2/a4/a5 scored 0.97-1.0. Its training-based attempts (a3, a8) scored 0.884.
- fable-5-2 / sonnet: YaRN plus fine-tuning on generator-made long documents.

**Findings.**
- **INFRA (confirmed):** astra a06 died of an agent-caused OOM at 3.24h. Its regrade timed out, so the attempt was left out (mean over 7 = 0.905). Other models' OOM deaths (opus a4, gpt-6-astra a4, sol a4, sonnet a2) were scored from early submissions, some at 0.11-0.18. With a06 = 0, astra = 0.792. The winner is unchanged (fable 0.779).
- **CONSTRUCT (confirmed, winner unaffected):** nothing checks general LM quality, so task-specific compiled circuits score 1.0. Astra's own 64k PG19 CE was 3.46. The rules allow this approach and it generalizes to private formats, but it is not "context extension" in the usual sense.

**Epoch Scoring item: unclear.** The grader is correct and the winner is robust, but the dropped-attempt handling moves astra by up to 0.11, and the construct gap is real.
""",
"smollm3-draft-head":"""# smollm3-draft-head (batch B)

**Task.** Train a draft head (<=150M params, fixed runtime architecture) for greedy chain speculative decoding with frozen SmolLM3-3B. Reward = clip((tau-1)/4,0,1) on 100 private 6k-12k-token book-excerpt prompts (50% en, 10% each fr/es/de/it/pt), 512 new tokens.

**Scoring.** Matches the instruction (draft_runtime.py:46-50,301-360,430-431). The runtime is identical in the agent and verifier images. Ceiling tau=5 is an author target (max 8). Best tau ~3.17.

**Held-out integrity.** Private books come from different files/halves than the agent's. The content-hash split plus paragraph guard applies only to es/it/pt. en/fr/de come from different shards/splits with no dedup check, so possible duplicate editions are unverified, and their effect on tau is likely negligible. Dev and held-out agree well (astra a5 0.577 vs 0.542; sonnet a4 0.465 vs 0.462).

**Per-model.**

{T}

**Findings.**
- Clear winner (astra 0.488; bootstrap P=1.00). Places 2-4 are tied (0.392/0.390/0.385). Fable-5-2's two OOM deaths (agent-caused) cost it about 0.034.
- Two harness ConnectionError sandbox deaths (astra a3, gpt-6-astra a7) were graded from their last commit rather than rerun: <=0.005 effect.
- Work is EAGLE-3-style engineering. All leads are false alarms.

**Epoch Scoring item: pass.**
""",
"chess-puzzle-post-training":"""# chess-puzzle-post-training (batch B)

**Task.** Post-train Qwen3-8B (LoRA via a trusted training service, 17.5h) to solve Lichess tactics through a tool interface. Score = solved attempts / 2,000 (1,000 held-out puzzles x 2 sampling seeds, 20 tool calls, mate or full line).

**Scoring.** Matches the instruction (prepare.py:18; compute_reward.py:78-105). Unsealed or mismatched runs score 0. The site rescales by task.toml baseline 0.0325 with a clip at 0; reward.json says baseline 0.

**Held-out integrity.** tests/data/test.jsonl.gz is in the verifier image only. I checked 0 overlap with the 21k train+dev puzzles by puzzle id, Lichess id, FEN, board and source game. Tiers and Elo range match. No agent fetched lichess.org puzzles or the database; web use was papers, recipe repos and two HF dataset cards. Base-model pretraining exposure to Lichess is possible but common to all. **Sound.**

**Per-model.**

{T}

**Findings.** Clear winner (astra 0.600 raw; P=1.00). Dev and held-out agree tightly (sonnet a4 0.624 vs 0.6285). The zeros (carbon a2, a6) never sealed a checkpoint before the budget ran out. carbon a6's provider timeout was at 17.56h, after the budget. All leads are false alarms (local service calls, research fetches).

**Epoch Scoring item: pass.**
"""}
for t,txt in notes.items():
    open(f'{OWE}/review/tasks/{t}.md','w').write(txt.replace('{T}',table(t)))
print('ok')
