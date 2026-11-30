"""3D training-throughput probe in pure JAX (TPU v6e1 / v5e1 / GPU L4 / CPU --tiny).

A single file, meant to be launched on a fresh machine (one file, then stop).
Net A: residual 3D U-Net (~25 M parameters), 128^3 then 192^3 patches, batch 2.
Net B: 3D ViT with 8^3 patches (~86 M parameters), 128^3 input, batch 2.
Precisions: float32 (matmul/conv at HIGHEST by default: true float32) and bfloat16
(weights AND activations in bfloat16, Adam moments in float32).

Design choices
- Dependencies: jax and numpy only. optax is NEVER used: Adam is written by hand, so it is
  identical on all machines and the dtype of the moments is controlled (the JSON reports it).
- Synthetic data created on the accelerator (jax.random inside a jit).
- A configuration that fails (memory): try without remat, then with remat (jax.checkpoint);
  if everything fails, the failure is recorded in the JSON and the run continues.
- Hard stop --hard-sec (600 s) by a watchdog thread: it prints the partial RESULT and exits.
- Peak memory: a process's `peak_bytes_in_use` is a running maximum; it is exact for the
  configuration only if `peak_is_new_max` is true (the order of the configurations accounts for it).

Output: one `CONFIG {json}` line per finished configuration, then a single `RESULT {json}` line.
Exit code 0 even if a config fails; 2 only for an invalid argument.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import threading
import time

PROBE_VERSION = "1.0"
DEFAULT_CONFIGS = [
    "A128-bfloat16", "B128-bfloat16", "A128-float32",
    "B128-float32", "A192-bfloat16", "A192-float32",
]
MIN_STEPS_REAL = 30
BATCH = 2

jax = jnp = lax = None  # loaded by load_jax(): the module stays importable without jax (tests)
ATTN_IMPL = "manual"

STATE = {"meta": {}, "configs": [], "emitted": False, "t0": time.perf_counter(), "json_out": ""}
LOCK = threading.Lock()


# --------------------------------------------------------------------------- pure utilities

def sanitize(o):
    """JSON strict : nan/inf -> None."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    return o


def param_count(shapes: dict) -> int:
    return int(sum(math.prod(s) for s in shapes.values()))


def throughput(steps: int, elapsed: float, batch: int, size: int) -> tuple[float, float]:
    """(steps per second, input voxels per second)."""
    sps = steps / max(elapsed, 1e-9)
    return sps, sps * batch * size ** 3


def is_oom(msg: str) -> bool:
    m = msg.lower()
    return any(t in m for t in ("resource_exhausted", "out of memory", "oom", "memoryerror",
                                "failed to allocate", "allocator"))


def parse_simulate(spec: str):
    """'A192' -> (pattern, False) ; 'A192:noremat' -> (pattern, True) (fails only without remat)."""
    if not spec:
        return None, False
    if spec.endswith(":noremat"):
        return spec[: -len(":noremat")], True
    return spec, False


def parse_config_name(name: str):
    net_size, dtype = name.split("-", 1)
    net, size = net_size[0], net_size[1:]
    if net not in ("A", "B") or size not in ("128", "192") or dtype not in ("float32", "bfloat16"):
        raise ValueError(f"configuration inconnue : {name}")
    return net, size, dtype


def make_cfg(net: str, tiny: bool) -> dict:
    if net == "A":
        if tiny:
            return {"net": "A", "chans": [4, 8, 8, 8, 8], "nb": 1}
        return {"net": "A", "chans": [32, 64, 128, 256, 256], "nb": 2}
    if tiny:
        return {"net": "B", "dim": 48, "layers": 2, "heads": 3, "mlp": 96, "patch": 4}
    return {"net": "B", "dim": 768, "layers": 12, "heads": 12, "mlp": 3072, "patch": 8}


def unet_shapes(cfg: dict) -> dict:
    ch, nb = cfg["chans"], cfg["nb"]
    S: dict = {}

    def gn(p, c):
        S[p + ".s"] = (c,)
        S[p + ".b"] = (c,)

    def cv(p, k, ci, co):
        S[p + ".w"] = (k, k, k, ci, co)
        S[p + ".b"] = (co,)

    def rb(p, ci, co):
        gn(p + ".gn1", ci)
        cv(p + ".c1", 3, ci, co)
        gn(p + ".gn2", co)
        cv(p + ".c2", 3, co, co)
        if ci != co:
            cv(p + ".sk", 1, ci, co)

    cv("stem", 3, 1, ch[0])
    for i in range(len(ch)):
        if i > 0:
            cv(f"e{i}.down", 2, ch[i - 1], ch[i])
        for j in range(nb):
            rb(f"e{i}.b{j}", ch[i], ch[i])
    for i in range(len(ch) - 2, -1, -1):
        rb(f"d{i}.b0", ch[i + 1] + ch[i], ch[i])
    cv("head", 1, ch[0], 1)
    return S


def vit_shapes(cfg: dict) -> dict:
    d, L, m, p = cfg["dim"], cfg["layers"], cfg["mlp"], cfg["patch"]
    return {
        "patch.w": (p, p, p, 1, d), "patch.b": (d,),
        "l.ln1.s": (L, d), "l.ln1.b": (L, d),
        "l.qkv.w": (L, d, 3 * d), "l.qkv.b": (L, 3 * d),
        "l.proj.w": (L, d, d), "l.proj.b": (L, d),
        "l.ln2.s": (L, d), "l.ln2.b": (L, d),
        "l.fc1.w": (L, d, m), "l.fc1.b": (L, m),
        "l.fc2.w": (L, m, d), "l.fc2.b": (L, d),
        "lnf.s": (d,), "lnf.b": (d,),
        "head.w": (d, p ** 3), "head.b": (p ** 3,),
    }


def shapes_for(cfg: dict) -> dict:
    return unet_shapes(cfg) if cfg["net"] == "A" else vit_shapes(cfg)


def target_range(net: str):
    return (20e6, 30e6) if net == "A" else (80e6, 92e6)


# --------------------------------------------------------------------------- jax

def load_jax():
    global jax, jnp, lax, ATTN_IMPL
    import jax as _jax
    import jax.numpy as _jnp
    from jax import lax as _lax
    jax, jnp, lax = _jax, _jnp, _lax
    ATTN_IMPL = "jax.nn.dot_product_attention" if hasattr(_jax.nn, "dot_product_attention") else "manual"


def init_params(shapes: dict, net: str, dtype, key):
    P = {}
    for i, (name, shp) in enumerate(shapes.items()):
        if name.endswith(".s"):
            a = jnp.ones(shp, jnp.float32)
        elif name.endswith(".b"):
            a = jnp.zeros(shp, jnp.float32)
        else:
            if net == "A":
                std = math.sqrt(2.0 / math.prod(shp[:-1]))
            else:
                std = 0.02
            a = jax.random.normal(jax.random.fold_in(key, i), shp, jnp.float32) * std
        P[name] = a.astype(dtype)
    return P


def conv(x, w, b, stride=1, pad="SAME"):
    y = lax.conv_general_dilated(
        x, w, (stride,) * 3, pad, dimension_numbers=("NDHWC", "DHWIO", "NDHWC"))
    return y + b


def gnorm(x, s, b):
    n, d, h, w, c = x.shape
    g = 8 if c % 8 == 0 else (4 if c % 4 == 0 else 1)
    xf = x.astype(jnp.float32).reshape(n, d, h, w, g, c // g)
    mu = xf.mean((1, 2, 3, 5), keepdims=True)
    var = ((xf - mu) ** 2).mean((1, 2, 3, 5), keepdims=True)
    xf = ((xf - mu) * lax.rsqrt(var + 1e-5)).reshape(n, d, h, w, c)
    return (xf * s.astype(jnp.float32) + b.astype(jnp.float32)).astype(x.dtype)


def layernorm(x, s, b):
    xf = x.astype(jnp.float32)
    mu = xf.mean(-1, keepdims=True)
    var = ((xf - mu) ** 2).mean(-1, keepdims=True)
    return (((xf - mu) * lax.rsqrt(var + 1e-5)) * s.astype(jnp.float32) + b.astype(jnp.float32)).astype(x.dtype)


def res_block(P, pre, x, cin, cout):
    h = jax.nn.silu(gnorm(x, P[pre + ".gn1.s"], P[pre + ".gn1.b"]))
    h = conv(h, P[pre + ".c1.w"], P[pre + ".c1.b"])
    h = jax.nn.silu(gnorm(h, P[pre + ".gn2.s"], P[pre + ".gn2.b"]))
    h = conv(h, P[pre + ".c2.w"], P[pre + ".c2.b"])
    if cin != cout:
        x = conv(x, P[pre + ".sk.w"], P[pre + ".sk.b"])
    return x + h


def rblock(P, pre, x, cin, cout, remat):
    f = lambda P_, x_: res_block(P_, pre, x_, cin, cout)  # noqa: E731
    return (jax.checkpoint(f) if remat else f)(P, x)


def unet_forward(P, x, cfg, remat):
    ch, nb = cfg["chans"], cfg["nb"]
    h = conv(x, P["stem.w"], P["stem.b"])
    skips = []
    for i in range(len(ch)):
        if i > 0:
            h = conv(h, P[f"e{i}.down.w"], P[f"e{i}.down.b"], stride=2, pad="VALID")
        for j in range(nb):
            h = rblock(P, f"e{i}.b{j}", h, ch[i], ch[i], remat)
        skips.append(h)
    for i in range(len(ch) - 2, -1, -1):
        h = jnp.repeat(jnp.repeat(jnp.repeat(h, 2, 1), 2, 2), 2, 3)
        h = jnp.concatenate([h, skips[i]], axis=-1)
        h = rblock(P, f"d{i}.b0", h, ch[i + 1] + ch[i], ch[i], remat)
    return conv(h, P["head.w"], P["head.b"])


def sincos(n, d):
    pos = jnp.arange(n, dtype=jnp.float32)[:, None]
    fr = jnp.exp(-math.log(10000.0) * (jnp.arange(d // 2, dtype=jnp.float32) * 2.0 / d))[None, :]
    return jnp.concatenate([jnp.sin(pos * fr), jnp.cos(pos * fr)], axis=-1)


def attention(q, k, v):
    if ATTN_IMPL != "manual":
        return jax.nn.dot_product_attention(q, k, v)
    sc = 1.0 / math.sqrt(q.shape[-1])
    s = jnp.einsum("bqhd,bkhd->bhqk", q, k).astype(jnp.float32) * sc
    p = jax.nn.softmax(s, axis=-1).astype(v.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", p, v)


def vit_forward(P, x, cfg, remat):
    p, dim, H = cfg["patch"], cfg["dim"], cfg["heads"]
    B, S = x.shape[0], x.shape[1]
    g = S // p
    t = conv(x, P["patch.w"], P["patch.b"], stride=p, pad="VALID").reshape(B, g ** 3, dim)
    t = t + sincos(g ** 3, dim).astype(t.dtype)[None]
    LP = {k: v for k, v in P.items() if k.startswith("l.")}

    def body(h, lp):
        a = layernorm(h, lp["l.ln1.s"], lp["l.ln1.b"])
        qkv = (a @ lp["l.qkv.w"] + lp["l.qkv.b"]).reshape(B, -1, 3, H, dim // H)
        o = attention(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]).reshape(B, -1, dim)
        h = h + (o @ lp["l.proj.w"] + lp["l.proj.b"])
        m = layernorm(h, lp["l.ln2.s"], lp["l.ln2.b"])
        m = jax.nn.gelu(m @ lp["l.fc1.w"] + lp["l.fc1.b"]) @ lp["l.fc2.w"] + lp["l.fc2.b"]
        return h + m, None

    if remat:
        body = jax.checkpoint(body)
    t, _ = lax.scan(body, t, LP)
    t = layernorm(t, P["lnf.s"], P["lnf.b"])
    t = t @ P["head.w"] + P["head.b"]
    t = t.reshape(B, g, g, g, p, p, p).transpose(0, 1, 4, 2, 5, 3, 6)
    return t.reshape(B, S, S, S, 1)


def make_step(fwd, lr=1e-4):
    f32 = jnp.float32

    def loss_fn(P, x, y):
        return jnp.mean((fwd(P, x).astype(f32) - y) ** 2)

    def step(P, m, v, t, x, y):
        loss, g = jax.value_and_grad(loss_fn)(P, x, y)
        t = t + 1.0
        c1, c2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
        nP, nm, nv = {}, {}, {}
        for k in P:
            g32 = g[k].astype(f32)
            mk = 0.9 * m[k] + 0.1 * g32
            vk = 0.999 * v[k] + 0.001 * g32 * g32
            upd = lr * (mk / c1) / (jnp.sqrt(vk / c2) + 1e-8)
            nP[k] = (P[k].astype(f32) - upd).astype(P[k].dtype)
            nm[k], nv[k] = mk, vk
        return nP, nm, nv, t, loss

    return step


def mem_stats(dev):
    try:
        s = dev.memory_stats()
    except Exception:
        s = None
    return s or None


# --------------------------------------------------------------------------- measurement

def run_attempt(name, net, size_key, dtype_name, remat, args, deadline):
    sizes = {"128": 16, "192": 32} if args.tiny else {"128": 128, "192": 192}
    S = sizes[size_key]
    cfg = make_cfg(net, args.tiny)
    shapes = shapes_for(cfg)
    n_formula = param_count(shapes)
    prec = "highest" if (dtype_name == "float32" and args.f32_precision == "highest") else "default"
    rec = {"remat": remat, "status": "failed", "matmul_precision": prec, "size_actual": S,
           "batch": BATCH, "param_count": n_formula}
    pat, only_noremat = parse_simulate(args.simulate_fail)
    if pat and pat in name and not (only_noremat and remat):
        raise RuntimeError("RESOURCE_EXHAUSTED: simulated out of memory (--simulate-fail)")
    dev = jax.devices()[0]
    before = mem_stats(dev)  # before any allocation of the config: used for `peak_is_new_max`
    pdt = getattr(jnp, dtype_name)
    key = jax.random.PRNGKey(0)
    import contextlib
    ctx = jax.default_matmul_precision("highest") if prec == "highest" else contextlib.nullcontext()
    with ctx:
        P = init_params(shapes, net, pdt, key)
        n_real = int(sum(int(a.size) for a in P.values()))
        rec["param_count_formula_ok"] = n_real == n_formula
        rec["param_dtype"] = sorted({str(a.dtype) for a in P.values()})
        m = {k: jnp.zeros(a.shape, jnp.float32) for k, a in P.items()}
        v = {k: jnp.zeros(a.shape, jnp.float32) for k, a in P.items()}
        rec["opt_state_dtype"] = "float32"
        gen = jax.jit(lambda k_: (
            jax.random.normal(k_, (BATCH, S, S, S, 1), jnp.float32).astype(pdt),
            jax.random.uniform(jax.random.fold_in(k_, 1), (BATCH, S, S, S, 1), jnp.float32)))
        x, y = gen(jax.random.fold_in(key, 999))
        x.block_until_ready()
        rec["input_dtype"] = str(x.dtype)
        fwd = lambda P_, x_: (unet_forward if net == "A" else vit_forward)(P_, x_, cfg, remat)  # noqa: E731
        rec["activation_dtype"] = str(jax.eval_shape(fwd, P, x).dtype)
        step = jax.jit(make_step(fwd), donate_argnums=(0, 1, 2))
        t = jnp.zeros((), jnp.float32)
        t0 = time.perf_counter()
        compiled = step.lower(P, m, v, t, x, y).compile()
        rec["compile_sec"] = round(time.perf_counter() - t0, 3)
        loss = None
        for _ in range(args.warmup):
            P, m, v, t, loss = compiled(P, m, v, t, x, y)
        loss.block_until_ready()
        done, t0 = 0, time.perf_counter()
        while done < args.steps:
            k = min(10, args.steps - done)
            for _ in range(k):
                P, m, v, t, loss = compiled(P, m, v, t, x, y)
            loss.block_until_ready()
            done += k
            if done < args.steps and time.perf_counter() > deadline:
                break
        el = time.perf_counter() - t0
    after = mem_stats(dev)
    sps, vps = throughput(done, el, BATCH, S)
    rec.update({
        "steps_measured": done, "warmup_steps": args.warmup, "measure_sec": round(el, 4),
        "steps_per_sec": round(sps, 5), "voxels_per_sec": round(vps, 1),
        "complete": done >= args.steps, "meets_min_steps": done >= (3 if args.tiny else MIN_STEPS_REAL),
        "final_loss": float(loss), "loss_finite": bool(math.isfinite(float(loss))),
        "status": "ok",
    })
    if after and "peak_bytes_in_use" in after:
        pk = after["peak_bytes_in_use"]
        prev = (before or {}).get("peak_bytes_in_use")
        rec["peak_bytes_in_use"] = pk
        rec["peak_gib"] = round(pk / 2 ** 30, 3)
        rec["peak_is_new_max"] = prev is None or pk > prev
        rec["bytes_limit_gib"] = round(after.get("bytes_limit", 0) / 2 ** 30, 3) or None
    else:
        rec["peak_bytes_in_use"] = None
        rec["peak_gib"] = None
    return rec


def run_config(name, args, deadline):
    net, size_key, dtype_name = parse_config_name(name)
    lo, hi = target_range(net)
    out = {"name": name, "net": net, "size": size_key, "dtype_requested": dtype_name,
           "status": "failed", "attempts": []}
    for remat in (False, True):
        try:
            rec = run_attempt(name, net, size_key, dtype_name, remat, args, deadline)
        except Exception as e:  # noqa: BLE001 : on note et on continue
            msg = f"{type(e).__name__}: {e}"
            rec = {"remat": remat, "status": "failed", "error_type": type(e).__name__,
                   "error": msg[:400], "oom": is_oom(msg)}
        finally:
            gc.collect()
            try:
                jax.clear_caches()
            except Exception:  # noqa: BLE001
                pass
        out["attempts"].append(rec)
        if rec["status"] == "ok":
            out.update({k: v for k, v in rec.items() if k != "status"})
            out["status"] = "ok"
            out["remat_used"] = remat
            if not args.tiny:
                out["param_count_in_target"] = lo <= rec["param_count"] <= hi
            break
        if not rec.get("oom"):
            break  # an error that is not a memory error: remat will not change anything
    if out["status"] != "ok":
        last = out["attempts"][-1]
        out["error"] = last.get("error")
        out["oom"] = last.get("oom", False)
    return out


# --------------------------------------------------------------------------- output / watchdog

def emit_result(hard_hit=False):
    with LOCK:
        if STATE["emitted"]:
            return
        STATE["emitted"] = True
        res = dict(STATE["meta"])
        res["configs"] = list(STATE["configs"])
        res["hard_limit_hit"] = hard_hit
        res["elapsed_sec"] = round(time.perf_counter() - STATE["t0"], 2)
        line = json.dumps(sanitize(res))
        sys.stdout.write("RESULT " + line + "\n")
        sys.stdout.flush()
        if STATE["json_out"]:
            try:
                with open(STATE["json_out"], "w", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError:
                pass


def watchdog_fire():
    sys.stdout.write("WATCHDOG: hard stop reached, partial RESULT\n")
    emit_result(hard_hit=True)
    sys.stdout.flush()
    os._exit(0)


def build_parser():
    ap = argparse.ArgumentParser(description="Sonde de debit 3D JAX (TPU/GPU/CPU).")
    ap.add_argument("--tiny", action="store_true", help="reseaux minuscules, test local CPU < 2 min")
    ap.add_argument("--configs", default="", help="comma-separated list of names (default: the 6)")
    ap.add_argument("--steps", type=int, default=None, help="measured steps (default 30; 3 with --tiny)")
    ap.add_argument("--warmup", type=int, default=None, help="warm-up steps (default 3; 1 with --tiny)")
    ap.add_argument("--hard-sec", type=float, default=600.0, help="hard stop of the run")
    ap.add_argument("--f32-precision", choices=("highest", "default"), default="highest",
                    help="highest = vrai float32 ; default = TF32 (A100) / passes bfloat16 (TPU)")
    ap.add_argument("--expect", choices=("any", "tpu", "gpu", "cpu"), default="any")
    ap.add_argument("--allow-cpu", action="store_true", help="allow a full run on CPU (not recommended)")
    ap.add_argument("--attention", choices=("auto", "manual"), default="auto")
    ap.add_argument("--simulate-fail", default="", help="test: name pattern that fails with OOM (suffix :noremat)")
    ap.add_argument("--json-out", default="", help="also writes the RESULT to this file")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.steps is None:
        args.steps = 3 if args.tiny else MIN_STEPS_REAL
    if args.warmup is None:
        args.warmup = 1 if args.tiny else 3
    names = [c.strip() for c in args.configs.split(",") if c.strip()] or list(DEFAULT_CONFIGS)
    try:
        for n in names:
            parse_config_name(n)
    except ValueError as e:
        print(f"argument invalide : {e}", file=sys.stderr)
        return 2
    STATE["json_out"] = args.json_out
    STATE["meta"] = {
        "probe": "sonde_tpu_3d", "probe_version": PROBE_VERSION, "tiny": args.tiny,
        "python": sys.version.split()[0], "hard_sec": args.hard_sec, "optimizer": "adam-main (no optax)",
        "optax_importable": importlib.util.find_spec("optax") is not None,
        "f32_precision": args.f32_precision, "min_steps": MIN_STEPS_REAL if not args.tiny else args.steps,
    }
    timer = threading.Timer(args.hard_sec, watchdog_fire)
    timer.daemon = True
    timer.start()
    try:
        load_jax()
    except Exception as e:  # noqa: BLE001
        STATE["meta"]["error"] = f"cannot import jax: {type(e).__name__}: {e}"[:300]
        timer.cancel()
        emit_result()
        return 0
    global ATTN_IMPL
    if args.attention == "manual":
        ATTN_IMPL = "manual"
    devs = jax.devices()
    try:
        import jaxlib
        jaxlib_version = jaxlib.__version__
    except Exception:  # noqa: BLE001
        jaxlib_version = None
    STATE["meta"].update({
        "jax_version": jax.__version__,
        "jaxlib_version": jaxlib_version,
        "devices": [str(d) for d in devs], "n_devices": len(devs),
        "platform": devs[0].platform, "device_kind": getattr(devs[0], "device_kind", None),
        "attention_impl": ATTN_IMPL, "used_device": str(devs[0]),
    })
    print("DEVICES " + json.dumps([str(d) for d in devs]), flush=True)
    wrong = (devs[0].platform == "cpu" and not args.tiny and not args.allow_cpu) or \
            (args.expect not in ("any", devs[0].platform))
    if wrong and not args.tiny:
        STATE["meta"]["error"] = (f"platform {devs[0].platform} != expected ({args.expect}) or CPU in a full run "
                                  "stopped before any computation so as not to waste compute units")
        timer.cancel()
        emit_result()
        return 0
    t_start = STATE["t0"]
    for name in names:
        left = args.hard_sec - (time.perf_counter() - t_start)
        if left < 40:
            STATE["configs"].append({"name": name, "status": "skipped_budget",
                                     "error": f"less than 40 s left out of {args.hard_sec:.0f}"})
            continue
        deadline = t_start + args.hard_sec - 15
        res = run_config(name, args, deadline)
        STATE["configs"].append(res)
        print("CONFIG " + json.dumps(sanitize(res)), flush=True)
    timer.cancel()
    emit_result()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
