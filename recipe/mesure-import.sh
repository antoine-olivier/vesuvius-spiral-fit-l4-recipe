#!/usr/bin/env bash
# Measurement of the native import of the Paris 4 fibers: throughput per slice + memory/I-O every 5 s.
# NOT RUN as such: no number in the submission text comes from this script (the import times of results 1 and 2
# come from the "import_100k*" lines of logs/*/timings.csv and from the report.json files written by the import tool).
# It is kept as the instrumented variant of the import stage of chain.sh.
# Usage: bash mesure-import.sh <label> <fiber_limit> [writers=32] [readers=4] [sqlite_cache_bytes=67108864]
#   e.g. reproduce the collapsed run : bash mesure-import.sh repro-full 0
#   e.g. "SQLite cache" cause        : bash mesure-import.sh cache8 700000 32 4 8388608
# Read-only on the sources; the new store goes to STORE_ROOT (use a local disk path, not a network mount); only
# logs and reports go to OUT_ROOT.
# Environment variables (no defaults; all four MUST be set):
#   OUT_ROOT    output folder for logs and reports
#   STORE_ROOT  folder that will hold the new stores
#   BIN         path to vc_object_import_afv (built by chain.sh stage 2b)
#   SRC         path to fibers.afv
set -u
LABEL=${1:?label}; LIMIT=${2:?fiber_limit (0 = all)}; SHARDS=${3:-32}; READERS=${4:-4}; CACHE=${5:-67108864}
OUT_ROOT="${OUT_ROOT:?OUT_ROOT is required}"
STORE_ROOT="${STORE_ROOT:?STORE_ROOT is required}"
BIN="${BIN:?BIN is required}"
SRC="${SRC:?SRC is required}"
OUT="$OUT_ROOT/results/import-$LABEL"; STORE="$STORE_ROOT/$LABEL"
mkdir -p "$OUT" "$STORE"
[ -e "$STORE/store.vcobj" ] && { echo "store already present: $STORE (delete it first, never overwrite)"; exit 2; }
cat > "$STORE/config.json" <<EOF
{"source":"$SRC","output":"$STORE/store.vcobj","volume_id":"20260411134726","scale_factor":4,"fiber_limit":$LIMIT,
 "shards":$SHARDS,"readers":$READERS,"sqlite_cache_bytes":$CACHE,"queue_bytes":134217728,"batch_bytes":8388608,
 "report":"$STORE/report.json"}
EOF
cp "$STORE/config.json" "$OUT/config.json"
t0=$(date +%s)
( "$BIN" "$STORE/config.json" > "$OUT/run.log" 2> "$OUT/stderr.log"; echo "exit=$? t=$(( $(date +%s) - t0 ))" > "$OUT/exit.txt" ) &
RUNPID=$!
echo "t_s,rss_kb,vmswap_kb,mem_available_kb,cached_kb,dirty_kb,writeback_kb,swap_used_kb,store_bytes" > "$OUT/proc.csv"
while kill -0 $RUNPID 2>/dev/null; do
  P=$(pgrep -f vc_object_import_afv | head -1)
  rss=$(awk '/VmRSS/{print $2}' /proc/$P/status 2>/dev/null); vsw=$(awk '/VmSwap/{print $2}' /proc/$P/status 2>/dev/null)
  mi() { awk -v k="$1:" '$1==k{print $2}' /proc/meminfo; }
  sw=$(( $(mi SwapTotal) - $(mi SwapFree) ))
  sz=$(du -sb "$STORE/store.vcobj" 2>/dev/null | cut -f1)
  echo "$(( $(date +%s) - t0 )),${rss:-},${vsw:-},$(mi MemAvailable),$(mi Cached),$(mi Dirty),$(mi Writeback),$sw,${sz:-}" >> "$OUT/proc.csv"
  sleep 5
done
cp "$STORE/report.json" "$OUT/report.json" 2>/dev/null
cat "$OUT/exit.txt"
