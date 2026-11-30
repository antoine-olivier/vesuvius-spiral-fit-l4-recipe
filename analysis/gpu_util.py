"""Mean GPU utilisation during the fits of the L4 matrix (column 4 of vram.csv).

Usage (from the repository root): python analysis/gpu_util.py [runs folder]
Default runs folder: <repository root>/logs/chain-L4/runs
vram.csv: timestamp, memory.used MiB, memory.total MiB, utilization.gpu %.
Only the samples taken during the fit are kept (memory used > 300 MiB).
"""
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
runs = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "chain-L4" / "runs"
for d in sorted(p for p in runs.iterdir() if p.is_dir()):
    f = d / "vram.csv"
    if not f.exists():
        print(d.name, "no vram.csv")
        continue
    util, mem = [], []
    for line in f.read_text().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            m, u = float(parts[1]), float(parts[3])
        except ValueError:
            continue
        if m > 300:
            mem.append(m)
            util.append(u)
    if not util:
        print(d.name, "no sample")
        continue
    util_s = sorted(util)
    print(
        f"{d.name}: n={len(util)} mean={statistics.mean(util):.1f}% "
        f"median={statistics.median(util):.0f}% p90={util_s[int(0.9 * len(util_s))]:.0f}% "
        f"max={max(util):.0f}%"
    )
