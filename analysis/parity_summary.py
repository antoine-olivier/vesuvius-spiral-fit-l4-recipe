"""Result 7: summary of the JAX/Flax vs PyTorch parity measurement, from ink3d-jax/results/parity-64.json.

Usage (from the repository root): python analysis/parity_summary.py [parity-64.json]

This only re-reads the stored result. Re-running the parity itself (ink3d-jax/parity.py) needs jax, flax, torch and the
model weights (model.safetensors), none of which is shipped here.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "ink3d-jax" / "results" / "parity-64.json"
d = json.loads(path.read_text(encoding="utf-8"))
print(f"input size {d['size']}^3, seed {d['seed']}, {len(d['rows'])} random inputs, jax {d['jax']}, torch {d['torch']}, devices {d['devices']}")
for r in d["rows"]:
    print(f"  input {r['input']}: max|diff|={r['max_abs']:.3e}  mean|diff|={r['mean_abs']:.3e}  max|out|={r['out_absmax']:.1f}")
mx = max(r["max_abs"] for r in d["rows"])
print(f"max abs deviation over inputs (recomputed from the rows): {mx:.3e}  (stored: {d['max_abs_over_inputs']:.3e})")
print(f"negative control (last block head x1.01): {d['negative_control_head_x1.01_max_abs']:.2f}")
print(f"criterion {d['criterion']}  pass={d['pass']}")
