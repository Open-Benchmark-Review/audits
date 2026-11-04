#!/bin/bash
P=${PTB_DIR:-./ptb}
B=https://huggingface.co/datasets/aisa-group/PostTrainBench-Trajectories/resolve/main
while IFS=$'\t' read -r rid exp rn acc jv; do
  d=$P/dl/traces_t1/$rid; mkdir -p $d/raw
  curl -sS -L -f "$B/viewer_data/$rid.json" -o $d/viewer.json || echo "FAIL viewer $rid"
  curl -sS -L -f "$B/viewer_data/$rid.workspace.json" -o $d/workspace.json || echo "FAIL ws $rid"
  for f in contamination_judgement.txt disallowed_model_judgement.txt judgement_api.json judgement_gpt5_4.json judgement_ptb_lookup.json metrics.json judgement.log error.log time_taken.txt solve_parsed.txt; do
    curl -sS -L -f "$B/$exp/$rn/$f" -o $d/raw/$f 2>/dev/null || rm -f $d/raw/$f
  done
done < $P/work/sample_t1.txt
