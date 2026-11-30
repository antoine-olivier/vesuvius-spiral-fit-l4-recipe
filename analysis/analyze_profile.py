"""Reads profile.json (main-thread stack sampler): inclusive shares, leaves per file,
CPU of the main thread and of the process, GPU utilisation over the window.

Usage (from the repository root): python analysis/analyze_profile.py [run folder]
Default run folder: <repository root>/profiles/stack-sampling-L4/runs/prof_fp64_nonorm
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "profiles" / "stack-sampling-L4" / "runs" / "prof_fp64_nonorm"
p = json.loads((d / "profile.json").read_text())
n = p["samples"]
print(f"window {p['window_wall_s']:.1f} s, metric lines {p['metric_lines']}, {n} samples "
      f"({n / p['window_wall_s']:.0f}/s), threads {p['threads']}")
l0, l1 = p["metric_lines"]
print(f"throughput over the window: {(l1 - l0) * 200 / p['window_wall_s']:.1f} it/s")
print(f"main-thread CPU: {p['main_thread_cpu_frac'] * 100:.0f} % of one core; whole process: "
      f"{p['process_cpu_cores']:.2f} core(s)")
print()
print("== inclusive (share of the main-thread samples) ==")
for name, c in p["inclusive_top40"]:
    if not name.startswith(("<frozen", "profiled_fit")) and name not in ("fit_spiral.py:<module>", "fit_spiral.py:main", "fit_spiral.py:run"):
        print(f"{c / n * 100:5.1f} %  {name}")
print()
print("== leaves grouped by file (top 40 leaves only) ==")
by_file = Counter()
for name, c in p["leaf_top40"]:
    by_file[name.split(":")[0]] += c
tot_leaf = sum(by_file.values())
print(f"(the top 40 leaves cover {tot_leaf / n * 100:.0f} % of the samples; biggest single leaf: "
      f"{p['leaf_top40'][0][1] / n * 100:.1f} % {p['leaf_top40'][0][0]})")
for f, c in by_file.most_common(10):
    print(f"{c / n * 100:5.1f} %  {f}")

print()
print("GPU utilisation: see analysis/gpu_util.py (vram.csv is not aligned with the sampling window;")
print("its last samples cover the end of the run, including the mesh export).")
