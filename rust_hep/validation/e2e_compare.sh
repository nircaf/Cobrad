#!/usr/bin/env bash
# End-to-end Rust vs Python comparison on reference runs produced by run_python_reference.py.
# usage: e2e_compare.sh RUST_BIN OUT_DIR  EDF_ROOT:STAGE:PY_WORKDIR [...]
#   PY_WORKDIR must contain pickles_sleep_stage/<project>/<stage>/ and py_dump/ (hep_*.npy, summary.json)
set -euo pipefail
BIN=$1; OUT=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
rm -rf "$OUT"; mkdir -p "$OUT"
status=0
for spec in "$@"; do
  IFS=: read -r ROOT STAGE PY <<<"$spec"
  PROJECT=$(basename "$ROOT")
  echo "=== $PROJECT / $STAGE"
  start=$(date +%s.%N)
  "$BIN" run "$ROOT" -o "$OUT" --stage "$STAGE" -q --no-dashboard >/dev/null
  end=$(date +%s.%N)
  printf "rust wall time: %.2f s\n" "$(echo "$end - $start" | bc)"
  python3 -c "import json;d=json.load(open('$PY/py_dump/summary.json'));print('python time: %.2f s (staging+cleaning %.2f, hep %.2f)'%(d['seconds_stage_extraction_cleaning']+d['seconds_hep'],d['seconds_stage_extraction_cleaning'],d['seconds_hep']))" 2>/dev/null || true
  PK="$PY/pickles_sleep_stage/$PROJECT/$STAGE"
  if [ -d "$PK" ]; then
    python3 "$HERE/compare_segments.py" "$OUT/segments/$PROJECT/$STAGE" "$PK" || status=1
    python3 "$HERE/compare_hep_outputs.py" "$OUT" "$PY/py_dump" "$PROJECT" "$STAGE" || status=1
  else
    echo "python produced no segment; rust run_status:"; cat "$OUT/results/${PROJECT}_${STAGE}/run_status.json"
  fi
done
"$BIN" dashboard -o "$OUT" >/dev/null
exit $status
