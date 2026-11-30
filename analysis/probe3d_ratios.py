"""Result 6: throughput ratios of the 3D probe (volume 128^3, batch 2, bf16) from probe-3d/results/*.log,
and the cost-per-step ratios derived from the Colab usage rates quoted in the text.

Usage (from the repository root): python analysis/probe3d_ratios.py

The usage rates (compute units per hour) are NOT in this repository: they are inputs taken from the text
(v6e1 6.09; L4 2.33 measured on weekend runs, or 1.94 in an earlier pilot). Everything else is read from the logs.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "probe-3d" / "results"
RATE_TPU_V6E1 = 6.09
RATE_L4 = {"2.33 (weekend runs)": 2.33, "1.94 (earlier pilot)": 1.94}


def load(name):
    out = {}
    for ln in (RES / name).read_text(encoding="utf-8").splitlines():
        if ln.startswith("CONFIG "):
            d = json.loads(ln[len("CONFIG "):])
            out[d["name"]] = d
    return out


dev = {"v6e1": load("tpu-v6e1.log"), "L4": load("gpu-l4.log"), "v5e1": load("tpu-v5e1.log")}
print("== bf16, 128^3, batch 2: steps/s, remat used, parameters ==")
for d, cfgs in dev.items():
    for n in ("A128-bfloat16", "B128-bfloat16"):
        c = cfgs.get(n)
        if not c or c.get("status") != "ok":
            print(f"{d:5s} {n}: status={c.get('status') if c else 'absent'}")
            continue
        print(f"{d:5s} {n}: {c['steps_per_sec']:.5f} steps/s  remat_used={c['remat_used']}  "
              f"param_count={c['param_count']} ({c['param_count'] / 1e6:.2f} M)  steps_measured={c['steps_measured']}")

print()
print("== throughput ratios against the L4 ==")
sps = {(d, n): dev[d][n]["steps_per_sec"] for d in dev for n in ("A128-bfloat16", "B128-bfloat16")
       if n in dev[d] and dev[d][n].get("status") == "ok"}
for n, label in (("B128-bfloat16", "3D ViT (net B)"), ("A128-bfloat16", "3D Conv (net A)")):
    for d in ("v6e1", "v5e1"):
        if (d, n) in sps and ("L4", n) in sps:
            print(f"{d} / L4 on {label}: {sps[(d, n)] / sps[('L4', n)]:.2f}x")

print()
print("== cost per step relative to the L4 (rates are inputs from the text, not from the logs) ==")
for n, label in (("B128-bfloat16", "3D ViT"), ("A128-bfloat16", "3D Conv")):
    ratio = sps[("v6e1", n)] / sps[("L4", n)]
    for rl, rate in RATE_L4.items():
        print(f"v6e1 {label}: {RATE_TPU_V6E1 / rate / ratio:.2f}x the L4 cost (L4 rate {rl})")
