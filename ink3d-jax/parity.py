"""Parity of JAX (Flax) against PyTorch CPU: 5 random inputs with a fixed seed, 64^3 (4.8 um grid of the network).

Usage: python -I -X utf8 parity.py <model.safetensors> [size=64] [n=5] [seed=20261127]
Writes a result JSON on stdout. Criterion: max |difference| <= 1e-3.
"""
import json
import sys
import time

import numpy as np
import torch

import jax
import jax.numpy as jnp

sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
import ref_torch
import model_jax

path = sys.argv[1]
size = int(sys.argv[2]) if len(sys.argv) > 2 else 64
n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 20261127

torch.set_num_threads(4)
net = ref_torch.load(path)
params = model_jax.load_params(path)
fwd = jax.jit(model_jax.Net().apply)

rng = np.random.default_rng(seed)
rows = []
for i in range(n):
    x = rng.random((1, 1, size, size, size), dtype=np.float32)  # normalised input [0,1]
    t0 = time.time()
    with torch.no_grad():
        yt = net(torch.from_numpy(x)).numpy()
    t1 = time.time()
    yj = np.asarray(fwd(params, jnp.asarray(np.transpose(x, (0, 2, 3, 4, 1)))))
    t2 = time.time()
    yj = np.transpose(yj, (0, 4, 1, 2, 3))
    d = np.abs(yt - yj)
    rows.append({"input": i, "max_abs": float(d.max()), "mean_abs": float(d.mean()),
                 "out_absmax": float(np.abs(yt).max()), "torch_s": round(t1 - t0, 2), "jax_s": round(t2 - t1, 2)})
    print(json.dumps(rows[-1]), file=sys.stderr, flush=True)

# negative control: weights of the last BasicBlock perturbed -> the difference must blow up (the test detects an error)
params_bad = jax.tree_util.tree_map(lambda a: a, params)
bad = dict(params_bad["params"])
head = dict(bad["head"])
head["kernel"] = head["kernel"] * 1.01
bad["head"] = head
yb = np.transpose(np.asarray(fwd({"params": bad}, jnp.asarray(np.transpose(x, (0, 2, 3, 4, 1))))), (0, 4, 1, 2, 3))
neg = float(np.abs(yt - yb).max())

res = {"weights": path, "size": size, "seed": seed, "jax": jax.__version__, "torch": torch.__version__,
       "devices": [str(d) for d in jax.devices()], "rows": rows,
       "max_abs_over_inputs": max(r["max_abs"] for r in rows), "negative_control_head_x1.01_max_abs": neg,
       "criterion": 1e-3, "pass": max(r["max_abs"] for r in rows) <= 1e-3 and neg > 1e-3}
print(json.dumps(res, indent=1))
