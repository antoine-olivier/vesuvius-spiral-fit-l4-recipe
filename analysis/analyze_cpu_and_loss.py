"""Step 8: (1) CPU per thread during the fits (cpu.log), (2) terms of the final loss, seed 1 against seeds 2 and 3.

Usage (from the repository root): python analysis/analyze_cpu_and_loss.py [logs folder]
Default logs folder: <repository root>/logs
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
lab = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs"
runs = lab / "seeds-L4" / "runs"

print("== CPU per thread (top samples every 30 s; main thread = 1st python line) ==")
for d in sorted(p for p in runs.iterdir() if p.is_dir() and (p / "cpu.log").exists()):
    blocks = (d / "cpu.log").read_text(errors="replace").split("--- ")[1:]
    top, others, idle = [], [], []
    for b in blocks:
        m_idle = re.search(r"([\d.]+) id", b)
        threads = [ln.split() for ln in b.splitlines() if re.match(r"\s*\d+ root", ln)]
        if not threads:
            continue
        cpus = [float(t[8]) for t in threads]
        top.append(cpus[0])
        others.append(max(cpus[1:]) if len(cpus) > 1 else 0.0)
        if m_idle:
            idle.append(float(m_idle.group(1)))
    n = len(top)
    if not n:
        print(d.name, "no sample")
        continue
    sat = sum(1 for x in top if x >= 90)
    print(f"{d.name}: n={n} main thread mean={sum(top)/n:.0f}% (>=90% in {sat}/{n}) ; "
          f"busiest 2nd thread max={max(others):.0f}% ; machine CPU idle mean={sum(idle)/len(idle):.0f}%")

print()
print("== Last metric (step 10,000): loss terms ==")
srcs = {"s1_fp64": lab / "chain-L4/runs/full_fp64_norm", "s1_fp32": lab / "chain-L4/runs/full_fp32_norm",
        "s2_fp64": runs / "s2_fp64_norm", "s2_fp32": runs / "s2_fp32_norm",
        "s3_fp64": runs / "s3_fp64_norm", "s3_fp32": runs / "s3_fp32_norm"}
rows = {}
for k, d in srcs.items():
    last = None
    for ln in (d / "metrics.jsonl").read_text().splitlines():
        if ln.strip():
            last = json.loads(ln)
    rows[k] = last["metrics"]
keys = [k for k, v in rows["s1_fp64"].items() if isinstance(v, (int, float))]
keys.sort(key=lambda k: -abs(rows["s1_fp64"][k] - rows["s2_fp64"].get(k, 0)))
print("term".ljust(40), *[k.ljust(9) for k in rows])
for k in keys[:10]:
    print(k.ljust(40), *[f"{rows[s].get(k, float('nan')):<9.3g}" for s in rows])
