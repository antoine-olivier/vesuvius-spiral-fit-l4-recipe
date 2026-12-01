#!/usr/bin/env bash
# Autonomous Linux (Colab Ubuntu) benchmark & regression suite for the
# vc_object_store UUID-routed objectReferenceSource C++ fix.
#
# Usage:
#   bash run_cpp_bench.sh [WORK_DIR]
#
# Expects apply_fix.py and bench_sharded_versions.cpp in the same directory
# as this script. Produces fix.patch, ctest_after.log, and results_summary.json
# in OUTPUT_DIR (defaults to SCRIPT_DIR/out or $OUTPUT_DIR if set).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${1:-/tmp/vc_shard_fix_bench}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/out}"
REPO_DIR="${WORK_DIR}/villa"
BUILD_DIR="${WORK_DIR}/build"
DATA_DIR="${WORK_DIR}/stores"
BENCH_BIN="${WORK_DIR}/bench_sharded_versions"
ITERATIONS="${BENCH_ITERATIONS:-5}"
JOBS="$(nproc 2>/dev/null || echo 4)"

mkdir -p "${WORK_DIR}" "${OUTPUT_DIR}" "${DATA_DIR}"

echo "=== [1/8] Installing C++ build dependencies ==="
SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
fi
export DEBIAN_FRONTEND=noninteractive
${SUDO} apt-get update -qq
${SUDO} apt-get install -y -qq --no-install-recommends \
    git ca-certificates python3 \
    build-essential cmake ninja-build pkg-config \
    libsqlite3-dev libssl-dev nlohmann-json3-dev \
    libzstd-dev libboost-dev libcurl4-openssl-dev zlib1g-dev \
    libconcurrentqueue-dev

# Ensure concurrentqueue provides a CMake config package (older Ubuntu apt
# packages ship headers without concurrentqueueConfig.cmake).
if ! find /usr/lib /usr/share /usr/local -name "concurrentqueueConfig.cmake" 2>/dev/null | grep -q .; then
    echo ">>> Installing header-only concurrentqueue CMake config into /usr/local"
    CQ_DIR="${WORK_DIR}/concurrentqueue"
    rm -rf "${CQ_DIR}"
    git clone --depth 1 https://github.com/cameron314/concurrentqueue.git "${CQ_DIR}"
    cmake -S "${CQ_DIR}" -B "${CQ_DIR}/build" -G Ninja -DCMAKE_INSTALL_PREFIX=/usr/local
    ${SUDO} cmake --install "${CQ_DIR}/build"
fi

echo "=== [2/8] Sparse-cloning ScrollPrize/villa HEAD ==="
if [ -d "${REPO_DIR}/.git" ]; then
    echo ">>> Reusing existing checkout at ${REPO_DIR}; resetting clean"
    git -C "${REPO_DIR}" checkout -- .
    git -C "${REPO_DIR}" clean -fd vc_object_store
else
    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/ScrollPrize/villa.git "${REPO_DIR}"
    git -C "${REPO_DIR}" sparse-checkout set \
        vc_object_store vc_reader volume-cartographer/scripts
fi
HEAD_SHA="$(git -C "${REPO_DIR}" rev-parse HEAD)"
HEAD_SUBJECT="$(git -C "${REPO_DIR}" log -1 --format=%s)"
echo ">>> villa HEAD: ${HEAD_SHA} (${HEAD_SUBJECT})"

echo "=== [3/8] Configuring and building vc_object_store (Release, BEFORE fix) ==="
cmake -S "${REPO_DIR}/vc_object_store" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DVC_OBJECT_STORE_BUILD_TESTS=ON \
    -DVC_OBJECT_STORE_BUILD_ADAPTERS=OFF \
    -DVC_OBJECT_STORE_BUILD_LINKING=OFF \
    -DVC_OBJECT_STORE_BUILD_TOOLS=OFF \
    -DVC_OBJECT_STORE_BUILD_SERVER=ON
cmake --build "${BUILD_DIR}" -j "${JOBS}"

build_bench() {
    local static_libs
    mapfile -t static_libs < <(find "${BUILD_DIR}/src" -name 'lib*.a' | sort)
    g++ -O3 -std=c++20 \
        -I"${REPO_DIR}/vc_object_store/include" \
        -I"${REPO_DIR}/vc_object_store/src" \
        -I"${REPO_DIR}/vc_reader/include" \
        -I"${BUILD_DIR}/src/reader/include" \
        "${SCRIPT_DIR}/bench_sharded_versions.cpp" \
        -Wl,--start-group "${static_libs[@]}" -Wl,--end-group \
        -lsqlite3 -lzstd -lcrypto -lcurl -lz -lm -lpthread -ldl \
        -o "${BENCH_BIN}"
}

build_bench

echo "=== [4/8] Creating 10k & 50k stores (1 shard vs 32 shards) & running BEFORE benchmarks ==="
CREATE_10K_S1="$("${BENCH_BIN}" create "${DATA_DIR}/store_10k_s1" 10000 1)"
CREATE_10K_S32="$("${BENCH_BIN}" create "${DATA_DIR}/store_10k_s32" 10000 32)"
CREATE_50K_S1="$("${BENCH_BIN}" create "${DATA_DIR}/store_50k_s1" 50000 1)"
CREATE_50K_S32="$("${BENCH_BIN}" create "${DATA_DIR}/store_50k_s32" 50000 32)"

get_path() {
    python3 -c 'import json,sys; print(json.loads(sys.argv[1])["path"])' "$1"
}

PATH_10K_S1="$(get_path "${CREATE_10K_S1}")"
PATH_10K_S32="$(get_path "${CREATE_10K_S32}")"
PATH_50K_S1="$(get_path "${CREATE_50K_S1}")"
PATH_50K_S32="$(get_path "${CREATE_50K_S32}")"

echo "${CREATE_10K_S1}"
echo "${CREATE_10K_S32}"
echo "${CREATE_50K_S1}"
echo "${CREATE_50K_S32}"

BEFORE_10K_S1="$("${BENCH_BIN}" run "${PATH_10K_S1}" "${ITERATIONS}")"
BEFORE_10K_S32="$("${BENCH_BIN}" run "${PATH_10K_S32}" "${ITERATIONS}")"
BEFORE_50K_S1="$("${BENCH_BIN}" run "${PATH_50K_S1}" "${ITERATIONS}")"
BEFORE_50K_S32="$("${BENCH_BIN}" run "${PATH_50K_S32}" "${ITERATIONS}")"

echo "BEFORE 10k  1-shard: ${BEFORE_10K_S1}"
echo "BEFORE 10k 32-shard: ${BEFORE_10K_S32}"
echo "BEFORE 50k  1-shard: ${BEFORE_50K_S1}"
echo "BEFORE 50k 32-shard: ${BEFORE_50K_S32}"

echo "=== [5/8] Applying C++ fix via apply_fix.py & generating fix.patch ==="
python3 "${SCRIPT_DIR}/apply_fix.py" "${REPO_DIR}"
# Verify idempotency immediately
python3 "${SCRIPT_DIR}/apply_fix.py" "${REPO_DIR}"
git -C "${REPO_DIR}" diff > "${OUTPUT_DIR}/fix.patch"
echo ">>> Wrote ${OUTPUT_DIR}/fix.patch ($(wc -l < "${OUTPUT_DIR}/fix.patch") lines)"

echo "=== [6/8] Incremental rebuild (AFTER fix) ==="
cmake --build "${BUILD_DIR}" -j "${JOBS}"
build_bench

echo "=== [7/8] Running full C++ CTest suite ==="
set +e
ctest --test-dir "${BUILD_DIR}" --output-on-failure -j "${JOBS}" | tee "${OUTPUT_DIR}/ctest_after.log"
CTEST_EXIT="${PIPESTATUS[0]}"
set -e
if [ "${CTEST_EXIT}" -ne 0 ]; then
    echo "ERROR: ctest failed with exit code ${CTEST_EXIT}" >&2
    exit "${CTEST_EXIT}"
fi

echo "=== [8/8] Running AFTER benchmarks on identical stores & writing results_summary.json ==="
AFTER_10K_S1="$("${BENCH_BIN}" run "${PATH_10K_S1}" "${ITERATIONS}")"
AFTER_10K_S32="$("${BENCH_BIN}" run "${PATH_10K_S32}" "${ITERATIONS}")"
AFTER_50K_S1="$("${BENCH_BIN}" run "${PATH_50K_S1}" "${ITERATIONS}")"
AFTER_50K_S32="$("${BENCH_BIN}" run "${PATH_50K_S32}" "${ITERATIONS}")"

echo "AFTER  10k  1-shard: ${AFTER_10K_S1}"
echo "AFTER  10k 32-shard: ${AFTER_10K_S32}"
echo "AFTER  50k  1-shard: ${AFTER_50K_S1}"
echo "AFTER  50k 32-shard: ${AFTER_50K_S32}"

# Write summary script to file and execute (clean, auditable JSON assembly).
SUMMARY_PY="${WORK_DIR}/write_summary.py"
cat > "${SUMMARY_PY}" <<'PYEOF'
import json
import os
import re
from pathlib import Path

ctest_log = Path(os.environ["CTEST_LOG"]).read_text(encoding="utf-8", errors="replace")
m = re.search(r"(\d+)% tests passed,\s*(\d+) tests failed out of (\d+)", ctest_log)
if m:
    pct, failed, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
    passed = total - failed
else:
    pct, failed, total, passed = None, None, None, None

cases = ["10k_1shard", "10k_32shard", "50k_1shard", "50k_32shard"]
before = {k: json.loads(os.environ[f"BEFORE_{k.upper()}"]) for k in cases}
after = {k: json.loads(os.environ[f"AFTER_{k.upper()}"]) for k in cases}

comparison = {}
for k in cases:
    b, a = before[k], after[k]
    comparison[k] = {
        "before_median_ms": round(b["median_ms"], 3),
        "after_median_ms": round(a["median_ms"], 3),
        "speedup_factor": round(b["median_ms"] / a["median_ms"], 3) if a["median_ms"] > 0 else None,
        "before_version_probes": b["trace_hits"]["version_probes"],
        "after_version_probes": a["trace_hits"]["version_probes"],
        "before_version_probes_per_ref": round(b["trace_hits"]["version_probes_per_ref"], 4),
        "after_version_probes_per_ref": round(a["trace_hits"]["version_probes_per_ref"], 4),
        "before_miss_version_probes_per_ref": round(b["trace_misses"]["version_probes_per_ref"], 4),
        "after_miss_version_probes_per_ref": round(a["trace_misses"]["version_probes_per_ref"], 4),
        "before_total_sql": b["trace_hits"]["sql_statements"],
        "after_total_sql": a["trace_hits"]["sql_statements"],
    }

summary = {
    "head_sha": os.environ["HEAD_SHA"],
    "head_subject": os.environ["HEAD_SUBJECT"],
    "build_type": "Release",
    "iterations": int(os.environ["ITERATIONS"]),
    "ctest": {
        "exit_code": int(os.environ["CTEST_EXIT"]),
        "passed": passed,
        "failed": failed,
        "total": total,
        "pass_percent": pct,
    },
    "comparison": comparison,
    "shard32_vs_shard1_ratio": {
        "10k_before": round(before["10k_32shard"]["median_ms"] / before["10k_1shard"]["median_ms"], 3),
        "10k_after": round(after["10k_32shard"]["median_ms"] / after["10k_1shard"]["median_ms"], 3),
        "50k_before": round(before["50k_32shard"]["median_ms"] / before["50k_1shard"]["median_ms"], 3),
        "50k_after": round(after["50k_32shard"]["median_ms"] / after["50k_1shard"]["median_ms"], 3),
    },
    "raw": {
        "before": before,
        "after": after,
    },
}

out_path = Path(os.environ["OUT_JSON"])
out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: summary[k] for k in ("head_sha", "ctest", "comparison", "shard32_vs_shard1_ratio")}, indent=2))
PYEOF

HEAD_SHA="${HEAD_SHA}" \
HEAD_SUBJECT="${HEAD_SUBJECT}" \
ITERATIONS="${ITERATIONS}" \
CTEST_EXIT="${CTEST_EXIT}" \
CTEST_LOG="${OUTPUT_DIR}/ctest_after.log" \
OUT_JSON="${OUTPUT_DIR}/results_summary.json" \
BEFORE_10K_1SHARD="${BEFORE_10K_S1}" \
BEFORE_10K_32SHARD="${BEFORE_10K_S32}" \
BEFORE_50K_1SHARD="${BEFORE_50K_S1}" \
BEFORE_50K_32SHARD="${BEFORE_50K_S32}" \
AFTER_10K_1SHARD="${AFTER_10K_S1}" \
AFTER_10K_32SHARD="${AFTER_10K_S32}" \
AFTER_50K_1SHARD="${AFTER_50K_S1}" \
AFTER_50K_32SHARD="${AFTER_50K_S32}" \
python3 "${SUMMARY_PY}"

echo "=== DONE ==="
echo "Patch:   ${OUTPUT_DIR}/fix.patch"
echo "CTest:   ${OUTPUT_DIR}/ctest_after.log"
echo "Summary: ${OUTPUT_DIR}/results_summary.json"
