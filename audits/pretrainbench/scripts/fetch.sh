#!/usr/bin/env bash
# Download everything this review read. Nothing downloaded is executed.
#   bash scripts/fetch.sh ./ptb
set -euo pipefail
OUT=${1:-./ptb}
mkdir -p "$OUT"/site/data/traces "$OUT"/site/papers "$OUT"/hf/data "$OUT"/site/blog
UA="Mozilla/5.0"

# Code: the only public commit (2026-12-04).
git clone -q https://github.com/PreTrainBench/PreTrainBench "$OUT/repo"
git -C "$OUT/repo" checkout -q bfe0202f79be94d2ec364387c03b90ddd596af63

# Site data (no version pinning is possible; we fetched it on 2026-12-14).
S=https://pretrainbench.org
for p in data/runs.json data/benchmarks-v3.json data/benchmarks.json data/references.json data/traces.json \
         data/models.json data/papers.json config.js; do
  curl -sL -A "$UA" "$S/$p" -o "$OUT/site/$p"
done
curl -sL -A "$UA" "$S/" -o "$OUT/site/index.html"
curl -sL -A "$UA" "$S/blog/can-agents-automate-pretraining/" -o "$OUT/site/blog/can-agents-automate-pretraining.html"
python3 -I -c "import json,sys; [print(x['id']) for x in json.load(open(sys.argv[1]))]" "$OUT/site/data/traces.json" |
  while read -r id; do curl -sL -A "$UA" "$S/data/traces/$id.json" -o "$OUT/site/data/traces/$id.json"; done
grep -oE '/papers/[0-9a-f-]+/' "$OUT/site/index.html" | sort -u | cut -d/ -f3 |
  while read -r id; do curl -sL -A "$UA" "$S/papers/$id/" -o "$OUT/site/papers/$id.html"; done

# Hugging Face traces at the revision we read (last updated 2026-12-09; no GPT-6.3 Astra runs).
REV=7ffb62ea69ed6905fad8807646aab665ac357266
for f in data/runs.parquet data/steps.parquet; do
  curl -sL "https://huggingface.co/datasets/PreTrainBench/traces/resolve/$REV/$f" -o "$OUT/hf/$f"
done
