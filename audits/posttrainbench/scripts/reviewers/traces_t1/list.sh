#!/bin/bash
P=${PTB_DIR:-./ptb}
while IFS=$'\t' read -r rid exp rn acc jv; do
  d=$P/dl/traces_t1/$rid; mkdir -p $d
  curl -sS -L "https://huggingface.co/api/datasets/aisa-group/PostTrainBench-Trajectories/tree/main/$exp/$rn" -o $d/_tree.json
  echo "== $rid"; python3 -I -c "import json,sys;[print(' ',x['path'].split('/')[-1],x.get('size')) for x in json.load(open(sys.argv[1]))]" $d/_tree.json
done < $P/work/sample_t1.txt
