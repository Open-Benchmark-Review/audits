#!/bin/bash
# usage: fetch_one.sh <relative path> <out dir>
p="$1"; out="$2/$p"; mkdir -p "$(dirname "$out")"; [ -s "$out" ] && exit 0
for i in 1 2 3; do
  code=$(curl -sS -L --max-time 300 -o "$out.part" -w "%{http_code}" "https://openworldengineer.mercor.com/traj/$p") && [ "$code" = 200 ] && mv "$out.part" "$out" && exit 0
  sleep $((i*3))
done
echo "FAILED $p $code"; rm -f "$out.part"
