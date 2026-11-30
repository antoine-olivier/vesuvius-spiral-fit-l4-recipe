"""Result 3 and 4 side checks, read from metrics.jsonl of the 8 runs of logs/chain-L4 and logs/seeds-L4:
  - dense_normals_loss at iteration 0 and at the last logged iteration (runs with normals);
  - nonfinite_grad_steps over ALL logged lines of each run (the text says zero non-finite gradient steps in 8 of 8 runs).

Usage (from the repository root): python analysis/check_nonfinite_normals.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
runs = {
    "s1_fp64_nonorm": LOGS / "chain-L4/runs/full_fp64_nonorm", "s1_fp32_nonorm": LOGS / "chain-L4/runs/full_fp32_nonorm",
    "s1_fp64_norm": LOGS / "chain-L4/runs/full_fp64_norm", "s1_fp32_norm": LOGS / "chain-L4/runs/full_fp32_norm",
    "s2_fp64_norm": LOGS / "seeds-L4/runs/s2_fp64_norm", "s2_fp32_norm": LOGS / "seeds-L4/runs/s2_fp32_norm",
    "s3_fp64_norm": LOGS / "seeds-L4/runs/s3_fp64_norm", "s3_fp32_norm": LOGS / "seeds-L4/runs/s3_fp32_norm",
}
zero = 0
for name, d in runs.items():
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
    nf = [r["metrics"]["nonfinite_grad_steps"] for r in rows]
    dn = [r["metrics"].get("dense_normals_loss") for r in rows]
    ok = all(v == 0 for v in nf)
    zero += ok
    dn_txt = f"dense_normals first(it {rows[0]['iteration']})={dn[0]:.2f} last(it {rows[-1]['iteration']})={dn[-1]:.2f}" if dn[0] is not None else "dense_normals not logged"
    print(f"{name}: lines={len(rows)} max nonfinite_grad_steps={max(nf)} all_zero={ok}; {dn_txt}")
print(f"runs with zero non-finite gradient steps on every logged line: {zero} of {len(runs)}")
