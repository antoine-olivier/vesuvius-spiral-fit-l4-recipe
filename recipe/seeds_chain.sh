#!/usr/bin/env bash
# Seeds 2 and 3 of the FP64 / FP32 runs with predicted normals (seed 1 is in logs/chain-L4/, see run_normals.sh).
# Driver: recipe (chain.sh with SKIP_FIT=1), normals, then a series of fits with optimizer_random_seed.
# Inputs: DEADLINE_EPOCH (epoch seconds at which compute must stop, required), RUNS_SPEC (default "2:64 2:32 3:64 3:32"
# = seed:precision), STEPS, OBJECT_STORE_AUTHOR (free-text label, default "fit-recipe").
# Expects chain.sh and summarize_run.py in $WORK (= /content/work): copy recipe/chain.sh and recipe/summarize_run.py there
# first (summarize_run.py is the same code as the heredoc in stage 6 of chain.sh; with SKIP_FIT=1 that stage is not reached).
set -euo pipefail

WORK="/content/work"
VILLA="$WORK/villa"
DATA="$WORK/data/phercparis4"
STORE="$WORK/store-100k/store.vcobj"
CACHE="$WORK/cache"
PACK_DIR="$CACHE/lasagna/paris4-las008/normals_g4"
URL="https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/lasagna_inputs/las_008_nx.ome.zarr.respool_g4_pair/"
STEPS="${STEPS:-10001}"
RUNS_SPEC="${RUNS_SPEC:-2:64 2:32 3:64 3:32}"
DEADLINE_EPOCH="${DEADLINE_EPOCH:?DEADLINE_EPOCH is required}"
OBJECT_STORE_AUTHOR="${OBJECT_STORE_AUTHOR:-fit-recipe}"
PY="$VILLA/spiral-fitting/.venv/bin/python"
export PATH="$HOME/.local/bin:$PATH"

ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }
beat() { while true; do sleep 45; echo "[HEARTBEAT $(ts)] alive"; done; }
beat &
HB_PID=$!
trap 'kill "$HB_PID" 2>/dev/null || true' EXIT

echo "=== SEEDS START $(ts) spec=[$RUNS_SPEC] steps=$STEPS deadline_epoch=$DEADLINE_EPOCH ==="
rm -f "$WORK/CHAIN_DONE"

# 1. Recipe (stages 1 to 5 of chain.sh), no fit
SKIP_FIT=1 TAG=recipe STEPS=1 bash "$WORK/chain.sh"

# 2. Predicted normals (9.6 GiB) and manifests
mkdir -p "$PACK_DIR"
if [ ! -f "$WORK/.normals_dl_done" ]; then
    T0=$(date +%s)
    echo "=== STAGE rclone_normals START $(ts) ==="
    rclone copy :http: "$PACK_DIR" --http-url "$URL" \
        --transfers 4 --checkers 4 --tpslimit 8 \
        --retries 10 --low-level-retries 30 --retries-sleep 15s \
        --stats 30s --stats-one-line -v
    echo "rclone_normals,$(( $(date +%s) - T0 )),$(ts)" >> "$WORK/timings.csv"
    touch "$WORK/.normals_dl_done"
fi

cat > "$WORK/lasagna-paris4-las008.json" <<'EOF'
{
  "format": "spiral-lasagna-source",
  "version": 1,
  "identity": "paris4-las008",
  "location": "local://paris4-las008",
  "group": "4",
  "stores": {
    "normal_x": "/content/work/dummy_nx",
    "normal_y": "/content/work/dummy_ny"
  },
  "base_shape_zyx": [18948, 8176, 8176],
  "source_to_base": 1,
  "scaledown": 2
}
EOF
cat > "$WORK/spiral-inputs-norm.json" <<EOF
{
  "schema_version": 1,
  "volume_uuid": "20260411134726",
  "scroll": {
    "name": "PHercParis4",
    "voxel_size_um": 9.6,
    "spiral_outward_sense": "CW",
    "base_shape_zyx": [18948, 8176, 8176]
  },
  "umbilicus": {"path": "$DATA/umbilicus.json"},
  "lasagna": {"manifest": "$WORK/lasagna-paris4-las008.json"}
}
EOF

# 3. Series of fits
OVERRIDES_BASE='"z_begin":7000,"z_end":7200,"input_use_normals":true,"input_use_gradient_magnitude":false,"object_store_refresh_links":false,"input_use_verified_patches":false,"input_disable_patches":true,"input_use_pcl_absolute":false,"input_use_pcl_relative":false,"input_use_pcl_same_winding":false,"input_use_pcl_drawn_control_points":false,"input_use_patch_overlaps":false,"input_use_outer_shell":false,"input_use_tracks":false,"input_use_winding_inference":false'
export WANDB_MODE=disabled
export FIT_SPIRAL_CACHE_DIR="$CACHE"
LAST_CODE=0

for spec in $RUNS_SPEC; do
    seed="${spec%%:*}"
    fp="${spec##*:}"
    tag="s${seed}_fp${fp}_norm"
    RUN="$WORK/runs/$tag"
    mkdir -p "$RUN"
    NOW=$(date +%s)
    # A 10,001-step run lasts at most ~1,000 s when warm: do not start a new run if it cannot finish before the deadline.
    if [ $(( DEADLINE_EPOCH - NOW )) -lt 1100 ]; then
        echo "SKIP $tag: less than 1100 s before the deadline" | tee -a "$WORK/chain.log"
        echo "skipped_deadline" > "$RUN/SKIPPED"
        continue
    fi
    export FIT_SPIRAL_CONFIG_OVERRIDES="{${OVERRIDES_BASE},\"optimizer_num_training_steps\":${STEPS},\"optimizer_random_seed\":${seed}}"
    export FIT_SPIRAL_MAX_PRECISION_FLOAT="$fp"
    export FIT_SPIRAL_RUN_DIR="$RUN"
    export FIT_SPIRAL_METRICS_HISTORY="$RUN/metrics.jsonl"
    echo "FIT_SPIRAL_CONFIG_OVERRIDES=$FIT_SPIRAL_CONFIG_OVERRIDES" > "$RUN/overrides.txt"
    : > "$RUN/vram.csv"
    : > "$RUN/cpu.log"
    : > "$RUN/run.log"
    rm -f "$RUN/metrics.jsonl"
    ( while true; do
        nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits >> "$RUN/vram.csv" 2>/dev/null || true
        sleep 5
      done ) &
    VRAM_PID=$!

    cd "$VILLA/spiral-fitting"
    T0=$(date +%s)
    echo "=== STAGE fit_${tag} START $(ts) seed=$seed fp=$fp ===" | tee -a "$WORK/chain.log"
    set +e
    /usr/bin/time -v -o "$RUN/time.txt" "$PY" fit_spiral.py \
        --inputs "$WORK/spiral-inputs-norm.json" \
        --object-store "$STORE" \
        --object-store-author "$OBJECT_STORE_AUTHOR" \
        --cache "$CACHE" >> "$RUN/run.log" 2>&1 &
    TIME_PID=$!
    STOP_REASON="completed"
    LASTCPU=0
    while kill -0 "$TIME_PID" 2>/dev/null; do
        sleep 10
        NOW=$(date +%s)
        EL=$(( NOW - T0 ))
        N=$(wc -l < "$RUN/metrics.jsonl" 2>/dev/null || echo 0)
        # Per-thread CPU sample of the Python process (instantaneous: 2nd iteration of top), every 30 s
        if [ $(( NOW - LASTCPU )) -ge 30 ]; then
            LASTCPU=$NOW
            PYPID=$(pgrep -n -f "^$PY fit_spiral.py" || true)
            if [ -n "$PYPID" ]; then
                { echo "--- $(ts) pid=$PYPID"; top -b -H -n 2 -d 2 -p "$PYPID" | awk '/^top -/{n++} n==2' | head -n 12; } >> "$RUN/cpu.log" 2>&1 || true
            fi
        fi
        if [ "$NOW" -ge "$DEADLINE_EPOCH" ]; then
            STOP_REASON="deadline_T1"
        elif [ "$EL" -ge 2400 ]; then
            STOP_REASON="timeout_2400s"
        elif [ "$EL" -ge 900 ] && [ "$N" -eq 0 ]; then
            STOP_REASON="no_step_900s"
        fi
        if [ "$STOP_REASON" != "completed" ]; then
            echo "WATCHDOG_FIT: $STOP_REASON at ${EL}s, steps=$N" | tee -a "$RUN/run.log" "$WORK/chain.log"
            pkill -TERM -f "fit_spiral.py" 2>/dev/null || true
            sleep 5
            pkill -KILL -f "fit_spiral.py" 2>/dev/null || true
            break
        fi
    done
    wait "$TIME_PID"
    CODE=$?
    set -e
    kill "$VRAM_PID" 2>/dev/null || true
    DT=$(( $(date +%s) - T0 ))
    echo "fit_${tag},$DT,$(ts)" >> "$WORK/timings.csv"
    echo "fit_end $(ts) code=$CODE reason=$STOP_REASON duration_s=$DT" | tee -a "$RUN/run.log" "$WORK/chain.log"
    "$PY" "$WORK/summarize_run.py" "$RUN" "$CODE" "$STOP_REASON" "$DT"
    LAST_CODE=$CODE
    if [ "$STOP_REASON" = "deadline_T1" ]; then break; fi
done

echo "done $(ts) code=$LAST_CODE" > "$WORK/CHAIN_DONE"
echo "=== SEEDS END $(ts) last_code=$LAST_CODE ==="
exit 0
