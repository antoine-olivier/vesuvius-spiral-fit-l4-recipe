#!/usr/bin/env bash
# Full Colab chain (recipe stages 1-5, then the fit):
# 1. System dependencies + tools
# 2. Clone villa 0bddf27 + uv sync --locked (Python 3.14) + build vc_object_import_afv
# 3. rclone download (fibers.afv + umbilicus.json, no normals)
# 4. Native import of 100,000 fibers (15 min cap)
# 5. Check of the fibers crossing the z window [Z0, Z1) (stops if 0)
# 6. fit_spiral.py run (STEPS steps, 45 min cap, stops if 0 steps after 20 min)
# Idempotent for stages 1-4: can be re-run with other overrides without redoing build/rclone/import.
#
# Environment variables (all optional): STEPS, Z0, Z1, TAG, EXTRA_OVERRIDES, MAX_PRECISION_FLOAT, FIT_MAX_SEC,
# NO_STEP_MAX_SEC, IMPORT_MAX_SEC, SKIP_FIT, FIT_SCRIPT (wrapper script used instead of fit_spiral.py),
# OBJECT_STORE_AUTHOR (free-text author label for the object store; default "fit-recipe").
# Expected machine: a Colab-like Ubuntu VM with root, working directory /content, one NVIDIA GPU.
set -euo pipefail

STEPS="${STEPS:-200}"
Z0="${Z0:-7000}"
Z1="${Z1:-7200}"
TAG="${TAG:-cal200}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"
MAX_PRECISION_FLOAT="${MAX_PRECISION_FLOAT:-64}"
OBJECT_STORE_AUTHOR="${OBJECT_STORE_AUTHOR:-fit-recipe}"
FIT_MAX_SEC="${FIT_MAX_SEC:-2700}"       # 45 min max for the calibration run
NO_STEP_MAX_SEC="${NO_STEP_MAX_SEC:-1200}" # 20 min max without a single counted step
IMPORT_MAX_SEC="${IMPORT_MAX_SEC:-900}"  # 15 min max for the import

WORK="/content/work"
VILLA="$WORK/villa"
BUILD="$WORK/build/vc-object-store"
DATA="$WORK/data/phercparis4"
STORE_DIR="$WORK/store-100k"
RUN="$WORK/runs/$TAG"
CACHE="$WORK/cache"
VILLA_COMMIT="0bddf2757ea1e97572e86d06d448d8e4a7e207b3"
ASH_URL="https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/"
JOBS="$(nproc)"

mkdir -p "$WORK" "$DATA" "$STORE_DIR" "$RUN" "$CACHE"
export PATH="$HOME/.local/bin:$PATH"

ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }
stage_start() {
    STAGE_NAME="$1"
    STAGE_T0="$(date +%s)"
    echo "=== STAGE ${STAGE_NAME} START $(ts) ==="
}
stage_end() {
    local t1 dt
    t1="$(date +%s)"
    dt=$((t1 - STAGE_T0))
    echo "=== STAGE ${STAGE_NAME} END $(ts) duration_s=${dt} ==="
    echo "${STAGE_NAME},${dt},$(ts)" >> "$WORK/timings.csv"
}

# Background heartbeat every 45 s
(
    while true; do
        sleep 45
        echo "[HEARTBEAT $(ts)] alive"
    done
) &
HB_PID=$!
cleanup() {
    kill "$HB_PID" 2>/dev/null || true
    if [ -n "${VRAM_PID:-}" ]; then kill "$VRAM_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT

echo "=== CHAIN START $(ts) STEPS=$STEPS Z=[$Z0,$Z1) TAG=$TAG JOBS=$JOBS ==="
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv || true
free -h || true
df -h /content || true

# --- STAGE 1: system dependencies ---
if [ ! -f "$WORK/.stage1_done" ]; then
    stage_start "deps"
    export DEBIAN_FRONTEND=noninteractive
    DEPS_SCRIPT="/tmp/install_build_deps.sh"
    DEPS_URL="https://raw.githubusercontent.com/ScrollPrize/villa/${VILLA_COMMIT}/volume-cartographer/scripts/install_build_deps.sh"
    curl -fsSL "$DEPS_URL" -o "$DEPS_SCRIPT"
    bash "$DEPS_SCRIPT" minimal-build
    apt-get update -qq
    apt-get install -y --no-install-recommends rclone time curl ninja-build cmake
    touch "$WORK/.stage1_done"
    stage_end
else
    echo "=== STAGE deps SKIPPED (already done) $(ts) ==="
fi

# --- STAGE 2a: uv + clone villa + uv sync ---
if [ ! -f "$WORK/.stage2a_done" ]; then
    stage_start "villa_sync"
    if ! command -v uv >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
    uv --version
    uv python install 3.14
    if [ ! -d "$VILLA/.git" ]; then
        git clone --filter=blob:none --sparse --no-checkout https://github.com/ScrollPrize/villa.git "$VILLA"
    fi
    cd "$VILLA"
    git sparse-checkout set spiral-fitting vc_reader vc_object_store volume-cartographer/scripts
    git fetch --depth 1 origin "$VILLA_COMMIT"
    git checkout --detach "$VILLA_COMMIT"
    git log -1 --format="villa %H %ci"
    cd "$VILLA/spiral-fitting"
    CMAKE_BUILD_PARALLEL_LEVEL="$JOBS" uv sync --locked --python 3.14
    touch "$WORK/.stage2a_done"
    stage_end
else
    echo "=== STAGE villa_sync SKIPPED (already done) $(ts) ==="
fi

# --- STAGE 2b: build vc_object_store (single target vc_object_import_afv) ---
if [ ! -f "$WORK/.stage2b_done" ]; then
    stage_start "build_store_tools"
    cmake -S "$VILLA/vc_object_store" -B "$BUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DVC_OBJECT_STORE_BUILD_ADAPTERS=ON \
        -DVC_OBJECT_STORE_BUILD_LINKING=OFF \
        -DVC_OBJECT_STORE_BUILD_TESTS=OFF
    cmake --build "$BUILD" --target vc_object_import_afv -j "$JOBS"
    find "$BUILD" -maxdepth 3 -type f -name 'vc_object_*' -perm -u+x -print
    test -x "$BUILD/bin/vc_object_import_afv"
    touch "$WORK/.stage2b_done"
    stage_end
else
    echo "=== STAGE build_store_tools SKIPPED (already done) $(ts) ==="
fi

# --- STAGE 3: rclone download (fibers.afv + umbilicus.json, no normals) ---
if [ ! -f "$WORK/.stage3_done" ]; then
    stage_start "rclone_inputs"
    rclone copy :http: "$DATA" --http-url "$ASH_URL" \
        --include "/umbilicus.json" --include "/fibers.afv" \
        --transfers 4 --checkers 4 --tpslimit 8 \
        --retries 10 --low-level-retries 30 --retries-sleep 15s \
        --stats 30s --stats-one-line -v
    ls -lh "$DATA/umbilicus.json" "$DATA/fibers.afv"
    sha256sum "$DATA/umbilicus.json"
    touch "$WORK/.stage3_done"
    stage_end
else
    echo "=== STAGE rclone_inputs SKIPPED (already done) $(ts) ==="
fi

# --- STAGE 4: native import of 100,000 fibers, single shard (shards=1, 15 min cap) ---
if [ ! -f "$WORK/.stage4_done" ]; then
    stage_start "import_100k_s1"
    rm -rf "$STORE_DIR/store.vcobj" "$STORE_DIR/report.json"
    cat > "$STORE_DIR/config-100k-s1.json" <<EOF
{"source":"$DATA/fibers.afv","output":"$STORE_DIR/store.vcobj","volume_id":"20260411134726","scale_factor":4,"fiber_limit":100000,"shards":1,"readers":4,"sqlite_cache_bytes":67108864,"queue_bytes":134217728,"batch_bytes":8388608,"report":"$STORE_DIR/report.json"}
EOF
    timeout "$IMPORT_MAX_SEC" "$BUILD/bin/vc_object_import_afv" "$STORE_DIR/config-100k-s1.json"
    ls -lh "$STORE_DIR/report.json" "$STORE_DIR/store.vcobj"
    cat "$STORE_DIR/report.json"
    echo ""
    touch "$WORK/.stage4_done"
    stage_end
else
    echo "=== STAGE import_100k_s1 SKIPPED (already done) $(ts) ==="
fi

# --- STAGE 5: manifest + check of the fibers crossing [Z0, Z1) ---
stage_start "verify_window"
cat > "$WORK/spiral-inputs-colab.json" <<EOF
{
  "schema_version": 1,
  "volume_uuid": "20260411134726",
  "scroll": {
    "name": "PHercParis4",
    "voxel_size_um": 9.6,
    "spiral_outward_sense": "CW"
  },
  "umbilicus": {"path": "$DATA/umbilicus.json"}
}
EOF

cat > "$WORK/verify_window.py" <<'PYEOF'
import json, sys
from pathlib import Path
import numpy as np
from vc_object_store import AfvSource, ObjectStore

afv_path = Path(sys.argv[1])
store_coll = Path(sys.argv[2])
z0, z1 = float(sys.argv[3]), float(sys.argv[4])
limit = int(sys.argv[5])

src = AfvSource(afv_path)
n_total = 0
n_cross = 0
z_mins, z_maxs = [], []
for i, row in enumerate(src):
    fid, name, family, count, length, bounds, annotation, raw = row
    b = np.asarray(bounds, dtype=np.float64).ravel()
    # bounds: [xmin, ymin, zmin, xmax, ymax, zmax] at scale_factor=4 (z_fit = z_afv / 4)
    zf_min = b[2] / 4.0
    zf_max = b[5] / 4.0
    z_mins.append(zf_min)
    z_maxs.append(zf_max)
    if zf_max >= z0 and zf_min < z1:
        n_cross += 1
    n_total += 1
    if n_total >= limit:
        break

store = ObjectStore.open(str(store_coll), read_only=True)
store_ok = store is not None
res = {
    "n_checked": n_total,
    "z0": z0,
    "z1": z1,
    "n_crossing_window": n_cross,
    "z_fit_min_overall": float(min(z_mins)) if z_mins else None,
    "z_fit_max_overall": float(max(z_maxs)) if z_maxs else None,
    "store_opened_ro": store_ok,
}
print("VERIFY_WINDOW_JSON=" + json.dumps(res), flush=True)
if n_cross <= 0:
    print("FATAL: 0 fibers cross the z window", file=sys.stderr, flush=True)
    sys.exit(2)
PYEOF

"$VILLA/spiral-fitting/.venv/bin/python" "$WORK/verify_window.py" \
    "$DATA/fibers.afv" "$STORE_DIR/store.vcobj" "$Z0" "$Z1" 100000 \
    | tee "$RUN/verify_window.out"
stage_end

# SKIP_FIT=1: recipe only (stages 1 to 5), no fit; the seeds driver (recipe/seeds_chain.sh) then runs its own fits.
if [ "${SKIP_FIT:-0}" = "1" ]; then
    echo "recipe_done $(ts)" > "$WORK/RECIPE_DONE"
    echo "=== CHAIN END (SKIP_FIT) $(ts) ==="
    exit 0
fi

# --- STAGE 6: fit_spiral.py run (FIT_MAX_SEC cap, NO_STEP_MAX_SEC without a step) ---
stage_start "fit_${TAG}"
BASE_OVERRIDES="{\"z_begin\":${Z0},\"z_end\":${Z1},\"optimizer_num_training_steps\":${STEPS},\"input_use_normals\":false,\"input_use_gradient_magnitude\":false,\"object_store_refresh_links\":false,\"input_use_verified_patches\":false,\"input_disable_patches\":true,\"input_use_pcl_absolute\":false,\"input_use_pcl_relative\":false,\"input_use_pcl_same_winding\":false,\"input_use_pcl_drawn_control_points\":false,\"input_use_patch_overlaps\":false,\"input_use_outer_shell\":false,\"input_use_tracks\":false,\"input_use_winding_inference\":false}"

if [ -n "$EXTRA_OVERRIDES" ]; then
    FINAL_OVERRIDES="$("$VILLA/spiral-fitting/.venv/bin/python" -c "import json,sys; d=json.loads(sys.argv[1]); d.update(json.loads(sys.argv[2])); print(json.dumps(d))" "$BASE_OVERRIDES" "$EXTRA_OVERRIDES")"
else
    FINAL_OVERRIDES="$BASE_OVERRIDES"
fi

echo "FIT_SPIRAL_CONFIG_OVERRIDES=$FINAL_OVERRIDES"
echo "FIT_SPIRAL_MAX_PRECISION_FLOAT=$MAX_PRECISION_FLOAT"
export FIT_SPIRAL_CONFIG_OVERRIDES="$FINAL_OVERRIDES"
export FIT_SPIRAL_MAX_PRECISION_FLOAT="$MAX_PRECISION_FLOAT"
export WANDB_MODE=disabled
export FIT_SPIRAL_RUN_DIR="$RUN"
export FIT_SPIRAL_METRICS_HISTORY="$RUN/metrics.jsonl"
export FIT_SPIRAL_CACHE_DIR="$CACHE"

# VRAM / GPU utilization probe every 5 s
: > "$RUN/vram.csv"
(
    while true; do
        nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits >> "$RUN/vram.csv" 2>/dev/null || true
        sleep 5
    done
) &
VRAM_PID=$!

cd "$VILLA/spiral-fitting"
: > "$RUN/run.log"
rm -f "$RUN/metrics.jsonl"

FIT_T0="$(date +%s)"
echo "fit_start $(ts) steps=$STEPS z=[$Z0,$Z1) tag=$TAG fp=$MAX_PRECISION_FLOAT" | tee -a "$RUN/run.log"

set +e
if [ -x /usr/bin/time ]; then
    /usr/bin/time -v -o "$RUN/time.txt" "$VILLA/spiral-fitting/.venv/bin/python" "${FIT_SCRIPT:-fit_spiral.py}" \
        --inputs "$WORK/spiral-inputs-colab.json" \
        --object-store "$STORE_DIR/store.vcobj" \
        --object-store-author "$OBJECT_STORE_AUTHOR" \
        --cache "$CACHE" >> "$RUN/run.log" 2>&1 &
else
    "$VILLA/spiral-fitting/.venv/bin/python" "${FIT_SCRIPT:-fit_spiral.py}" \
        --inputs "$WORK/spiral-inputs-colab.json" \
        --object-store "$STORE_DIR/store.vcobj" \
        --object-store-author "$OBJECT_STORE_AUTHOR" \
        --cache "$CACHE" >> "$RUN/run.log" 2>&1 &
fi
FIT_PID=$!

STOP_REASON="completed"
while kill -0 "$FIT_PID" 2>/dev/null; do
    sleep 10
    NOW="$(date +%s)"
    ELAPSED=$((NOW - FIT_T0))
    STEPS_DONE=0
    if [ -f "$RUN/metrics.jsonl" ]; then
        STEPS_DONE="$(wc -l < "$RUN/metrics.jsonl" || echo 0)"
    fi
    if [ "$ELAPSED" -ge "$FIT_MAX_SEC" ]; then
        STOP_REASON="timeout_${FIT_MAX_SEC}s"
        echo "WATCHDOG_FIT: stopped at ${ELAPSED}s (cap ${FIT_MAX_SEC}s), steps=${STEPS_DONE}" | tee -a "$RUN/run.log"
        pkill -TERM -P "$FIT_PID" 2>/dev/null || true
        kill -TERM "$FIT_PID" 2>/dev/null || true
        sleep 5
        pkill -KILL -P "$FIT_PID" 2>/dev/null || true
        kill -KILL "$FIT_PID" 2>/dev/null || true
        break
    fi
    if [ "$ELAPSED" -ge "$NO_STEP_MAX_SEC" ] && [ "$STEPS_DONE" -eq 0 ]; then
        STOP_REASON="no_step_${NO_STEP_MAX_SEC}s"
        echo "WATCHDOG_FIT: 0 steps after ${ELAPSED}s (cap ${NO_STEP_MAX_SEC}s), stopped" | tee -a "$RUN/run.log"
        pkill -TERM -P "$FIT_PID" 2>/dev/null || true
        kill -TERM "$FIT_PID" 2>/dev/null || true
        sleep 5
        pkill -KILL -P "$FIT_PID" 2>/dev/null || true
        kill -KILL "$FIT_PID" 2>/dev/null || true
        break
    fi
done
wait "$FIT_PID"
FIT_CODE=$?
set -e

kill "$VRAM_PID" 2>/dev/null || true
VRAM_PID=""
FIT_T1="$(date +%s)"
FIT_DT=$((FIT_T1 - FIT_T0))
echo "fit_end $(ts) code=$FIT_CODE reason=$STOP_REASON duration_s=$FIT_DT" | tee -a "$RUN/run.log"
stage_end

# Numeric run summary
cat > "$WORK/summarize_run.py" <<'PYEOF'
import json, os, hashlib, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
fit_code = int(sys.argv[2])
stop_reason = sys.argv[3]
fit_dt = int(sys.argv[4])

metrics_path = run_dir / "metrics.jsonl"
n_steps = 0
first_m = last_m = None
if metrics_path.exists():
    lines = [l.strip() for l in metrics_path.read_text().splitlines() if l.strip()]
    n_steps = len(lines)
    if lines:
        first_m = json.loads(lines[0])
        last_m = json.loads(lines[-1])

vram_peak = None
vram_path = run_dir / "vram.csv"
if vram_path.exists():
    vals = []
    for l in vram_path.read_text().splitlines():
        parts = [p.strip() for p in l.split(",")]
        if len(parts) >= 2:
            try:
                vals.append(float(parts[1]))
            except ValueError:
                pass
    if vals:
        vram_peak = max(vals)

files_sha = {}
for p in sorted(run_dir.glob("*")):
    if p.is_file() and p.stat().st_size < 200_000_000:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        files_sha[p.name] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}

summary = {
    "fit_code": fit_code,
    "stop_reason": stop_reason,
    "fit_duration_s": fit_dt,
    "metrics_lines": n_steps,
    "sec_per_step_wall": round(fit_dt / n_steps, 4) if n_steps > 0 else None,
    "vram_peak_mib": vram_peak,
    "first_metric": first_m,
    "last_metric": last_m,
    "files": files_sha,
}
out_p = run_dir / "summary.json"
out_p.write_text(json.dumps(summary, indent=2))
print("SUMMARY_JSON=" + json.dumps(summary), flush=True)
PYEOF

"$VILLA/spiral-fitting/.venv/bin/python" "$WORK/summarize_run.py" "$RUN" "$FIT_CODE" "$STOP_REASON" "$FIT_DT"

echo "=== CHAIN END $(ts) fit_code=$FIT_CODE reason=$STOP_REASON ==="
echo "done $(ts) code=$FIT_CODE reason=$STOP_REASON" > "$WORK/CHAIN_DONE"
exit "$FIT_CODE"
