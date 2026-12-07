#!/bin/bash
# usage: fetch_traj.sh <trial id> <out dir>
t="$1"; out="$2/$t.json"; [ -s "$out" ] && exit 0
B="https://www.oddish.app/api/public/experiments/4lKaClk_NT_2ZdCAV5y2Ciy-H15YyX_vsjND08xDc1Y"
for i in 1 2 3; do
  code=$(curl -sS -L --max-time 300 -o "$out.part" -w "%{http_code}" "$B/trials/$t/trajectory?read_view=true") && [ "$code" = 200 ] && mv "$out.part" "$out" && exit 0
  sleep $((i*5))
done
echo "FAILED $t $code"; rm -f "$out.part"
