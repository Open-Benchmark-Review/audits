#!/usr/bin/env bash
# Downloads everything this audit read. Nothing downloaded is executed.
# Usage: bash scripts/fetch.sh <out_dir>
set -euo pipefail
OUT="${1:?usage: fetch.sh <out_dir>}"
mkdir -p "$OUT/site/blog" "$OUT/hf"
# Benchmark code, pinned to the commit we reviewed.
git clone https://github.com/aisa-group/PostTrainBench.git "$OUT/repo"
git -C "$OUT/repo" checkout 62c69d36a7cd1a3fb4f50e9e6352c2df13e85ccf
# Leaderboard data and release notes.
for f in scores-v1.2.js scores.js scores-v1.js config.js; do
  curl -sSL -o "$OUT/site/$f" "https://posttrainbench.com/$f"
done
curl -sSL -o "$OUT/site/blog/v11.html"  https://posttrainbench.com/blog/posttrainbench-1-1/
curl -sSL -o "$OUT/site/blog/v12.html"  https://posttrainbench.com/blog/posttrainbench-1-2/
curl -sSL -o "$OUT/site/blog/epoch.html" https://posttrainbench.com/blog/epoch-ai-review-response/
curl -sSL -o "$OUT/site/epoch_review.html" https://epoch.ai/benchmarks/post-train-bench/review
# Public traces: the index (per-run scores and judge verdicts). Individual runs are fetched by run_id from
# https://huggingface.co/datasets/aisa-group/PostTrainBench-Trajectories/resolve/main/viewer_data/<run_id>.json
curl -sSL -o "$OUT/hf/index.json" \
  https://huggingface.co/datasets/aisa-group/PostTrainBench-Trajectories/resolve/main/viewer_data/index.json
