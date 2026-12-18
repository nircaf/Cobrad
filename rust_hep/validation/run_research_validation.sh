#!/usr/bin/env bash
# Validate the research feature families against the Python references.
# Usage: run_research_validation.sh PY_DUMP_DIR EDF_DIR SEGMENT_PARQUET_DIR CLEAN_DUMPS_DIR WORK_DIR
#   PY_DUMP_DIR       run_python_reference.py dump (rpeaks_<pid>.npy, yasa_preds/proba_<el>.npy)
#   EDF_DIR           the EDFs the YASA dumps came from (<pid>.edf)
#   SEGMENT_PARQUET_DIR  cleaned segments (pickle_to_segment_parquet.py output)
#   CLEAN_DUMPS_DIR   dump_clean_intermediates.py outputs (one sub-directory per fixture)
# Builds research_check (dev profile), writes ref/*.json, rep_*.json and the Parquet outputs in WORK_DIR.
set -euo pipefail
PY=$1; EDF=$2; SEG=$3; CLEAN=$4; W=$5
HERE=$(cd "$(dirname "$0")" && pwd)
REF="$HERE/research_features_reference.py"
mkdir -p "$W/ref" "$W/out"
(cd "$HERE/.." && cargo build --bin research_check)
BIN=${CARGO_TARGET_DIR:-$HERE/../target}/debug/research_check
for r in "$PY"/rpeaks_*.npy; do
  p=$(basename "$r" .npy); p=${p#rpeaks_}
  python "$REF" hrv "$r" "$W/ref/hrv_$p.json"
  "$BIN" hrv "$r" "$W/ref/hrv_$p.json" "$W/out" > "$W/rep_hrv_$p.json"
done
python "$REF" hypno "$PY" "$W/ref/hypno.json"
for e in "$EDF"/*.edf; do
  p=$(basename "$e" .edf)
  "$BIN" hypno "$e" "$PY" "$W/ref/hypno.json" "$W/out" > "$W/rep_hypno_$p.json"
done
for s in "$SEG"/*.parquet; do
  p=$(basename "$s" .parquet)
  python "$REF" bandpower "$s" "$W/ref/bp_$p.json"
  "$BIN" bandpower "$s" "$W/ref/bp_$p.json" "$W/out" > "$W/rep_bp_$p.json"
done
for d in "$CLEAN"/*/; do
  k=$(basename "$d")
  [ -f "$d/noisy_0.json" ] || continue
  python "$REF" qc "$d" "$W/ref/qc_$k.json"
  "$BIN" qc "$d" "$W/ref/qc_$k.json" "$W/out/qc_$k" > "$W/rep_qc_$k.json"
done
echo "reports in $W/rep_*.json (JSON after the cleaning/staging log lines)"
