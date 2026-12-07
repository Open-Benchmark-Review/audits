#!/bin/bash
t="$1"; out="$2/$t.json"; [ -s "$out" ] && exit 0
B="https://www.oddish.app/api/public/experiments/HMAQ-3IBoZeGJcio2ck9n9IOgA-WOiWwE3CNGGyzsJY"
code=000
for i in 1 2 3; do
  code=$(curl -sS -L --max-time 300 -o "$out.part" -w "%{http_code}" "$B/trials/$t/trajectory?read_view=true") && [ "$code" = 200 ] && mv "$out.part" "$out" && exit 0
  sleep $((i*3))
done
echo "FAILED $t $code"; rm -f "$out.part"
