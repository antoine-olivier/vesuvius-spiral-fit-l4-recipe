"""Summarises the Chrome trace of the torch profiler: GPU busy time against step duration, number and duration
of the kernels, time spent in the CUDA API (launches, synchronisations).
Prints a short JSON. Originally run on the VM against /content/work/runs/*/profile.out; here it takes a path
(plain JSON or .gz) and defaults to profiles/torchprof-L4/profile.out.gz in this repository.

Usage (from the repository root): python analysis/trace_summary.py [profile.out | profile.out.gz]
"""
import glob
import gzip
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if len(sys.argv) > 1:
    paths = [sys.argv[1]]
else:
    paths = sorted(glob.glob(str(ROOT / "profiles" / "torchprof-L4" / "profile.out.gz")))
print("TRACES", [Path(p).name for p in paths], flush=True)
if not paths:
    sys.exit(2)
path = paths[-1]
data = json.load(gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8"))
ev = [e for e in data["traceEvents"] if e.get("ph") == "X" and "dur" in e]
print("EVENTS", len(ev), "CATS", sorted({str(e.get("cat")) for e in ev}), flush=True)

steps = sorted((e for e in ev if str(e.get("name", "")).startswith("ProfilerStep#") and "gpu" not in str(e.get("cat", ""))),
               key=lambda e: e["ts"])
gpu_cats = sorted(c for c in {str(e.get("cat")) for e in ev} if any(k in c.lower() for k in ("kernel", "memcpy", "memset")))
gpu = [e for e in ev if str(e.get("cat")) in gpu_cats]
rt = [e for e in ev if str(e.get("cat")) == "cuda_runtime"]


def union_len(intervals):
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


out = {"trace": Path(path).name, "gpu_cats": gpu_cats, "steps": []}
for s in steps:
    t0, t1 = s["ts"], s["ts"] + s["dur"]
    ks = [(max(e["ts"], t0), min(e["ts"] + e["dur"], t1)) for e in gpu if e["ts"] < t1 and e["ts"] + e["dur"] > t0]
    kd = [e["dur"] for e in gpu if t0 <= e["ts"] < t1]
    r = [e for e in rt if t0 <= e["ts"] < t1]
    launch = sum(e["dur"] for e in r if "Launch" in e["name"])
    sync = sum(e["dur"] for e in r if "Synchronize" in e["name"] or e["name"].startswith("cudaMemcpy") or "EventQuery" in e["name"])
    out["steps"].append({
        "name": s["name"], "step_wall_ms": s["dur"] / 1000,
        "gpu_busy_ms_union": union_len(ks) / 1000,
        "gpu_busy_pct": 100 * union_len(ks) / s["dur"],
        "kernels": len(kd),
        "kernel_mean_us": (sum(kd) / len(kd)) if kd else None,
        "kernel_median_us": st.median(kd) if kd else None,
        "cuda_launch_api_ms": launch / 1000,
        "cuda_sync_api_ms": sync / 1000,
        "cuda_runtime_calls": len(r),
    })
# Most expensive kernels over all the profiled steps
if steps:
    lo, hi = steps[0]["ts"], steps[-1]["ts"] + steps[-1]["dur"]
    tot = {}
    for e in gpu:
        if lo <= e["ts"] < hi:
            n = e["name"][:90]
            c = tot.setdefault(n, [0, 0.0])
            c[0] += 1
            c[1] += e["dur"]
    out["top_kernels"] = sorted(((n, c[0], c[1] / 1000) for n, c in tot.items()), key=lambda x: -x[2])[:12]
print("TRACE_SUMMARY_JSON=" + json.dumps(out), flush=True)
