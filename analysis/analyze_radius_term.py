"""Trajectory of unattached_pcl_radius_loss (and of the total loss) for the 6 runs with normals
+ the 2 runs without normals of seed 1.

Usage (from the repository root): python analysis/analyze_radius_term.py [logs folder]
Default logs folder: <repository root>/logs
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
lab = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs"
runs = {
    "s1_fp64_norm": lab / "chain-L4/runs/full_fp64_norm",
    "s1_fp32_norm": lab / "chain-L4/runs/full_fp32_norm",
    "s1_fp64_nonorm": lab / "chain-L4/runs/full_fp64_nonorm",
    "s1_fp32_nonorm": lab / "chain-L4/runs/full_fp32_nonorm",
    "s2_fp64_norm": lab / "seeds-L4/runs/s2_fp64_norm",
    "s2_fp32_norm": lab / "seeds-L4/runs/s2_fp32_norm",
    "s3_fp64_norm": lab / "seeds-L4/runs/s3_fp64_norm",
    "s3_fp32_norm": lab / "seeds-L4/runs/s3_fp32_norm",
}
data = {}
for k, d in runs.items():
    rows = []
    for ln in (d / "metrics.jsonl").read_text().splitlines():
        if ln.strip():
            o = json.loads(ln)
            rows.append(o)
    data[k] = rows

first = next(iter(data.values()))[0]
print("keys of a line:", [k for k in first if k != "metrics"])
print("metrics keys containing 'radius' or 'pcl':", [k for k in first["metrics"] if "radius" in k or "pcl" in k])
step_key = next((k for k in first if "step" in k or "iter" in k), None)
print("step key:", step_key)

KEY = "unattached_pcl_radius_loss"
print()
print(f"== {KEY} per step (every ~2000 iterations) ==")
n = len(next(iter(data.values())))
idx = [0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
print("line".ljust(6), *[k.ljust(15) for k in data])
for i in idx:
    cells = []
    for k, rows in data.items():
        if i < len(rows):
            cells.append(f"{rows[i]['metrics'].get(KEY, float('nan')):<15.4g}")
        else:
            cells.append("-".ljust(15))
    st = next(iter(data.values()))[i].get(step_key) if step_key and i < n else i
    print(str(st).ljust(6), *cells)

print()
print("== loss terms of the last point, all runs (value x weight not known here: raw values) ==")
last = {k: rows[-1]["metrics"] for k, rows in data.items()}
names = [k for k in last["s1_fp64_norm"] if k.endswith("_loss")]
print("term".ljust(36), *[k[:14].ljust(15) for k in data])
for name in names:
    print(name.ljust(36), *[f"{last[k].get(name, float('nan')):<15.4g}" for k in data])
