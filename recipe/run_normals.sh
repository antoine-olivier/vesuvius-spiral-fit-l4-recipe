#!/usr/bin/env bash
# 10,001-step fit WITH predicted normals (input_use_normals=true), seed 1 (default seed), z window [7000, 7200).
# Produces the runs full_fp64_norm (MAX_PRECISION_FLOAT=64, default) and full_fp32_norm (MAX_PRECISION_FLOAT=32)
# of logs/chain-L4/runs/. Run after recipe/chain.sh stages 1-5 (store, umbilicus, window check) on the same machine,
# with recipe/summarize_run.py copied to $WORK.
#
# This is the shell script that the original driver embedded and wrote to disk (one copy for FP64, one for FP32);
# the two copies differed only by the precision, the run tag, and the (already downloaded) normals step, so they are
# merged here with MAX_PRECISION_FLOAT. The normals download runs only if $WORK/.normals_dl_done is absent.
#
# Environment variables (optional): MAX_PRECISION_FLOAT (64 or 32), OBJECT_STORE_AUTHOR (free-text label, default
# "fit-recipe").
set -euo pipefail
WORK="/content/work"
VILLA="$WORK/villa"
DATA="$WORK/data/phercparis4"
STORE="$WORK/store-100k/store.vcobj"
CACHE="$WORK/cache"
PACK_DIR="$CACHE/lasagna/paris4-las008/normals_g4"
P="${MAX_PRECISION_FLOAT:-64}"
OBJECT_STORE_AUTHOR="${OBJECT_STORE_AUTHOR:-fit-recipe}"
TAG="full_fp${P}_norm"
RUN="$WORK/runs/$TAG"
URL="https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/lasagna_inputs/las_008_nx.ome.zarr.respool_g4_pair/"

mkdir -p "$PACK_DIR" "$RUN"
ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }

# 1. Download of the predicted normals (9.6 GiB, pre-packed respool)
if [ ! -f "$WORK/.normals_dl_done" ]; then
    T0=$(date +%s)
    echo "=== STAGE rclone_normals START $(ts) ==="
    rclone copy :http: "$PACK_DIR" --http-url "$URL" \
        --transfers 4 --checkers 4 --tpslimit 8 \
        --retries 10 --low-level-retries 30 --retries-sleep 15s \
        --stats 30s --stats-one-line -v
    ls -lh "$PACK_DIR"
    T1=$(date +%s)
    echo "rclone_normals,$((T1-T0)),$(ts)" >> "$WORK/timings.csv"
    echo "=== STAGE rclone_normals END $(ts) duration_s=$((T1-T0)) ==="
    touch "$WORK/.normals_dl_done"
else
    echo "=== STAGE rclone_normals SKIPPED ==="
fi

# 2. Lasagna manifest + spiral-inputs-norm.json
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

# 3. 10,001-step fit WITH NORMALS (input_use_normals=true)
OVERRIDES='{"z_begin":7000,"z_end":7200,"optimizer_num_training_steps":10001,"input_use_normals":true,"input_use_gradient_magnitude":false,"object_store_refresh_links":false,"input_use_verified_patches":false,"input_disable_patches":true,"input_use_pcl_absolute":false,"input_use_pcl_relative":false,"input_use_pcl_same_winding":false,"input_use_pcl_drawn_control_points":false,"input_use_patch_overlaps":false,"input_use_outer_shell":false,"input_use_tracks":false,"input_use_winding_inference":false}'
export FIT_SPIRAL_CONFIG_OVERRIDES="$OVERRIDES"
export FIT_SPIRAL_MAX_PRECISION_FLOAT="$P"
export WANDB_MODE=disabled
export FIT_SPIRAL_RUN_DIR="$RUN"
export FIT_SPIRAL_METRICS_HISTORY="$RUN/metrics.jsonl"
export FIT_SPIRAL_CACHE_DIR="$CACHE"

: > "$RUN/vram.csv"
(
    while true; do
        nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits >> "$RUN/vram.csv" 2>/dev/null || true
        sleep 5
    done
) &
VRAM_PID=$!
trap 'kill "$VRAM_PID" 2>/dev/null || true' EXIT

cd "$VILLA/spiral-fitting"
: > "$RUN/run.log"
rm -f "$RUN/metrics.jsonl"
T0=$(date +%s)
echo "=== STAGE fit_${TAG} START $(ts) ==="
set +e
/usr/bin/time -v -o "$RUN/time.txt" "$VILLA/spiral-fitting/.venv/bin/python" fit_spiral.py \
    --inputs "$WORK/spiral-inputs-norm.json" \
    --object-store "$STORE" \
    --object-store-author "$OBJECT_STORE_AUTHOR" \
    --cache "$CACHE" >> "$RUN/run.log" 2>&1 &
FIT_PID=$!

STOP_REASON="completed"
while kill -0 "$FIT_PID" 2>/dev/null; do
    sleep 10
    EL=$(( $(date +%s) - T0 ))
    N=0
    [ -f "$RUN/metrics.jsonl" ] && N=$(wc -l < "$RUN/metrics.jsonl" || echo 0)
    if [ "$EL" -ge 3600 ]; then
        STOP_REASON="timeout_3600s"
        pkill -TERM -P "$FIT_PID" 2>/dev/null || true; kill -TERM "$FIT_PID" 2>/dev/null || true
        sleep 5
        pkill -KILL -P "$FIT_PID" 2>/dev/null || true; kill -KILL "$FIT_PID" 2>/dev/null || true
        break
    fi
    if [ "$EL" -ge 900 ] && [ "$N" -eq 0 ]; then
        STOP_REASON="no_step_900s"
        pkill -TERM -P "$FIT_PID" 2>/dev/null || true; kill -TERM "$FIT_PID" 2>/dev/null || true
        sleep 5
        pkill -KILL -P "$FIT_PID" 2>/dev/null || true; kill -KILL "$FIT_PID" 2>/dev/null || true
        break
    fi
done
wait "$FIT_PID"
CODE=$?
set -e
kill "$VRAM_PID" 2>/dev/null || true
DT=$(( $(date +%s) - T0 ))
echo "fit_${TAG},$DT,$(ts)" >> "$WORK/timings.csv"
echo "fit_end $(ts) code=$CODE reason=$STOP_REASON duration_s=$DT" | tee -a "$RUN/run.log"
"$VILLA/spiral-fitting/.venv/bin/python" "$WORK/summarize_run.py" "$RUN" "$CODE" "$STOP_REASON" "$DT"
echo "done $(ts) code=$CODE reason=$STOP_REASON" > "$WORK/CHAIN_DONE"
