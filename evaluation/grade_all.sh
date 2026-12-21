#!/bin/bash
# Grades the 1,188 responses twice:
#   graded/raw       code as the model emitted it
#   graded/repaired  code after the syntactic repair (repair.py)
# One JSON per response in each directory; Correctness and Domain Coverage are
# both in it. Resumable. Run from the repository root, after download_domains.sh:
#   bash evaluation/grade_all.sh [parallel jobs]
set -eu
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
J="${1:-$(nproc)}"
EV="$ROOT/evaluation"; G="$ROOT/graded"
mkdir -p "$G/raw" "$G/repaired"

# A grader killed from outside (a call that cannot be interrupted, or out of
# memory) leaves no JSON; aggregate.py then records that response as a timeout.
grade () {
  ls "$ROOT"/responses/*.txt | MODE="$1" xargs -P "$J" -I{} bash -c \
    'f=$(basename "$1" .txt); [ -s "'"$G"'/$MODE/$f.json" ] || timeout -k 5 800 python3 "'"$EV"'/grade.py" "$1" || true' _ {} || true
}
echo "[1/2] raw";      grade raw
echo "[2/2] repaired"; grade repaired

for d in raw repaired; do echo "$d: $(ls "$G/$d" | wc -l) graded"; done
python3 "$EV/aggregate.py" --out "${OUT:-$ROOT/data}"
