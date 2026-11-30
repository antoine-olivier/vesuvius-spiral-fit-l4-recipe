"""Smoothed total loss: mean and median of the last 10 logged points (steps 8200 to 10000), per run,
with the unattached_pcl_radius_loss term apart, and FP32 - FP64 difference per seed (runs with normals).

Usage (from the repository root): python analysis/analyze_loss_smooth.py [logs folder]
Default logs folder: <repository root>/logs
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
lab = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs"
runs = {
    (1, 64): lab / "chain-L4/runs/full_fp64_norm", (1, 32): lab / "chain-L4/runs/full_fp32_norm",
    (2, 64): lab / "seeds-L4/runs/s2_fp64_norm", (2, 32): lab / "seeds-L4/runs/s2_fp32_norm",
    (3, 64): lab / "seeds-L4/runs/s3_fp64_norm", (3, 32): lab / "seeds-L4/runs/s3_fp32_norm",
}
K = 10
res = {}
for key, d in runs.items():
    rows = [json.loads(x)["metrics"] for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
    tail = rows[-K:]
    tot = [r["total_loss"] for r in tail]
    rad = [r["unattached_pcl_radius_loss"] for r in tail]
    rest = [r["total_loss"] - r["unattached_pcl_radius_loss"] for r in tail]
    res[key] = {"tot_mean": st.mean(tot), "tot_med": st.median(tot), "rad_mean": st.mean(rad),
                "rad_max": max(rad), "rest_mean": st.mean(rest), "rest_sd": st.stdev(rest)}

lines = [f"| Seed | Precision | Total loss mean ({K} last points) | median | radius term mean | radius max | loss without radius mean ± sd |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
for (s, fp), r in sorted(res.items()):
    lines.append(f"| {s} | FP{fp} | {r['tot_mean']:.2f} | {r['tot_med']:.2f} | {r['rad_mean']:.2f} | {r['rad_max']:.1f} | {r['rest_mean']:.3f} ± {r['rest_sd']:.3f} |")
lines.append("")
for label, key in (("Total loss (mean)", "tot_mean"), ("Loss without radius term (mean)", "rest_mean")):
    diffs = [res[(s, 32)][key] - res[(s, 64)][key] for s in (1, 2, 3)]
    m64 = st.mean(res[(s, 64)][key] for s in (1, 2, 3))
    m32 = st.mean(res[(s, 32)][key] for s in (1, 2, 3))
    lines.append(f"- {label}: FP64 {m64:.3f}, FP32 {m32:.3f} ; FP32 - FP64 difference per seed: " + " / ".join(f"{x:+.3f}" for x in diffs))
text = "\n".join(lines)
print(text)
