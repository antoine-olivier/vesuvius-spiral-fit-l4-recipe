"""Attributes the CUDA launches (cuda_runtime *LaunchKernel*) of one profiled step to the enclosing Python functions.
Usage (from the repository root): python -I analysis/launch_attrib.py [profile.out.gz]
Default: profiles/torchprof-L4/profile.out.gz
"""
import collections
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "profiles" / "torchprof-L4" / "profile.out.gz")
data = json.load(gzip.open(path, "rt", encoding="utf-8"))
ev = [e for e in data["traceEvents"] if e.get("ph") == "X" and "dur" in e]
steps = sorted((e for e in ev if str(e.get("name", "")).startswith("ProfilerStep#") and e.get("cat") == "user_annotation"),
               key=lambda e: e["ts"])
st = steps[1] if len(steps) > 1 else steps[0]
t0, t1 = st["ts"], st["ts"] + st["dur"]
pyf = [e for e in ev if e.get("cat") == "python_function" and t0 <= e["ts"] <= t1]
launch = [e for e in ev if e.get("cat") == "cuda_runtime" and "Launch" in e.get("name", "") and t0 <= e["ts"] <= t1]
print("step", st["name"], "dur_ms", st["dur"] / 1e3, "pyfuncs", len(pyf), "launches", len(launch))

# fit_spiral / villa functions only (not torch internals)
def own(name):
    return not any(k in name for k in ("torch/", "torch\\", "<built-in", "contextlib", "threading", "nn/modules", "autograd", "_ops.py", "_tensor.py", "functional.py"))

incl = collections.Counter()
incl_t = collections.Counter()
inner = collections.Counter()
pyf_own = [e for e in pyf if own(e["name"])]
for L in launch:
    ts = L["ts"]
    encl = [e for e in pyf_own if e["ts"] <= ts <= e["ts"] + e["dur"] and e.get("tid") == L.get("tid")]
    if not encl:
        inner["<none>"] += 1
        continue
    for e in {x["name"] for x in encl}:
        incl[e] += 1
    innermost = min(encl, key=lambda e: e["dur"])
    inner[innermost["name"]] += 1
for e in pyf_own:
    incl_t[e["name"]] += e["dur"]

print("\n== launches, innermost function (top 30) ==")
for k, v in inner.most_common(30):
    print(f"{v:5d}  {k[:150]}")
print("\n== launches, inclusive (top 30) ==")
for k, v in incl.most_common(30):
    print(f"{v:5d}  {incl_t[k]/1e3:7.2f} ms  {k[:150]}")
