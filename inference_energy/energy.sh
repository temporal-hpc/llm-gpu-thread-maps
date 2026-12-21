#!/bin/bash
# Energy of the LLM inference: one inference per (model, domain, samples) cell,
# in the order of order.txt, while nvidia-smi logs the power of every visible
# GPU every 100 ms. The request of a cell is its first sample
# (payloads/<cell>__1.json, from inference/make_payloads.py). Before the
# measurement with 20 samples of each (model, domain) every model is unloaded,
# so that measurement includes loading the model. Pure bash, as drive.sh: the
# official ollama image has no curl and no Python. Resumable.
#   Output: $OUT/energy_logs/<name>.smi, $OUT/energy_raw/<name>.raw and
#   $OUT/energy_times.txt (name, start and end of the request, in seconds).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT:-$ROOT/results}"
mkdir -p "$OUT/energy_logs" "$OUT/energy_raw"

req () {  # $1 = method, $2 = path, $3 = body
  exec 4<>/dev/tcp/127.0.0.1/11434 || return 1
  printf '%s %s HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s' "$1" "$2" "${#3}" "$3" >&4
  cat <&4; exec 4<&- 2>/dev/null; exec 4>&- 2>/dev/null
}
unload_all () {
  for m in $(req GET /api/ps "" | grep -o '"name":"[^"]*"' | cut -d'"' -f4); do
    req POST /api/generate "{\"model\": \"$m\", \"keep_alive\": 0}" > /dev/null
  done
  sleep 10
}
post () {  # $1 = json payload, $2 = output file
  local len; len=$(wc -c < "$1")
  exec 3<>/dev/tcp/127.0.0.1/11434 || return 1
  { printf 'POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n' "$len"
    cat "$1"; } >&3
  cat <&3 > "$2"
  exec 3<&- 2>/dev/null; exec 3>&- 2>/dev/null
}

until (exec 3<>/dev/tcp/127.0.0.1/11434) 2>/dev/null; do sleep 3; done
exec 3<&- 2>/dev/null; exec 3>&- 2>/dev/null
n=0
while read -r b p; do
  [ -s "$OUT/energy_raw/$b.raw" ] && continue
  case "$b" in *_st20) unload_all ;; esac
  nvidia-smi --query-gpu=timestamp,index,power.draw --format=csv,noheader,nounits -lms 100 > "$OUT/energy_logs/$b.smi" &
  mon=$!
  s=$(date +%s.%N)
  post "$ROOT/payloads/$p.json" "$OUT/energy_raw/$b.tmp" && mv "$OUT/energy_raw/$b.tmp" "$OUT/energy_raw/$b.raw"
  e=$(date +%s.%N)
  kill $mon 2>/dev/null; wait $mon 2>/dev/null
  echo "$b $s $e" >> "$OUT/energy_times.txt"
  n=$((n+1)); echo "  $b  (energy $n)"
  sleep 3
done < "$ROOT/inference_energy/order.txt"
unload_all
echo "ENERGY_DONE n=$n"
