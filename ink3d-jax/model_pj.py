"""U-Net 3D residuel ink_paris4_3d_4.8um_gambiarra en JAX pur (sans flax).

Pourquoi : flax.linen casse sous JAX 0.11.2 sur les VM Colab TPU (get_opaque_trace_state supprime,
note Gaia 25/11). Meme arbre de parametres que model_jax.convert() (lot C, parite 1,11e-4 contre la
transcription PyTorch), donc les poids publics se chargent sans changement de noms.
Disposition NDHWC, noyaux DHWIO. API utilisee : jax.lax seulement (compatible JAX >= 0.4).
"""
import hashlib
import json
import struct

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

FEATURES = [32, 64, 128, 256, 320]
BLOCKS = [1, 2, 2, 2, 2]
STRIDES = [1, 2, 2, 2, 2]
EPS = 1e-5
WEIGHTS_SHA256 = None  # verifie par l'appelant si fourni (NOTE-MESURE lot C : a3986efb...1a433)


def _conv(x, k, stride):
    ks = k.shape[0]
    p = (ks - 1) // 2
    return lax.conv_general_dilated(x, k, window_strides=(stride,) * 3, padding=[(p, p)] * 3,
                                    dimension_numbers=("NDHWC", "DHWIO", "NDHWC"))


def _cnr(p, x, stride, act):
    x = _conv(x, p["conv"]["kernel"], stride)
    if "bias" in p["conv"]:
        x = x + p["conv"]["bias"]
    mean = x.mean(axis=(1, 2, 3), keepdims=True)
    var = ((x - mean) ** 2).mean(axis=(1, 2, 3), keepdims=True)
    x = (x - mean) * lax.rsqrt(var + EPS)
    x = x * p["norm_weight"] + p["norm_bias"]
    return jax.nn.leaky_relu(x, 0.01) if act else x


def _avg_pool(x, s):
    y = lax.reduce_window(x, 0.0, lax.add, (1, s, s, s, 1), (1, s, s, s, 1), "VALID")
    return y / float(s ** 3)


def _block(p, x, stride):
    r = x
    if stride != 1:
        r = _avg_pool(r, stride)
    if "skip" in p:
        r = _cnr(p["skip"], r, 1, False)
    out = _cnr(p["conv1"], x, stride, True)
    out = _cnr(p["conv2"], out, 1, False)
    return jax.nn.leaky_relu(out + r, 0.01)


def _convt(p, x):
    y = jnp.einsum("ndhwc,cabeo->ndahbweo", x, p["kernel"])
    n, d, _, h, _, w, _, o = y.shape
    return y.reshape(n, d * 2, h * 2, w * 2, o) + p["bias"]


def apply(params, x):
    """params : {"params": {...}} (arbre de convert()). x : (N, D, H, W, 1). Retour : logits (N, D, H, W, 1)."""
    p = params["params"]
    skips = []
    for i, n in enumerate(BLOCKS):
        for j in range(n):
            x = _block(p[f"enc{i}_{j}"], x, STRIDES[i] if j == 0 else 1)
        skips.append(x)
    for s in range(1, len(FEATURES)):
        x = _convt(p[f"up{s - 1}"], x)
        x = jnp.concatenate([x, skips[-(s + 1)]], axis=-1)
        x = _cnr(p[f"dec{s - 1}"], x, 1, True)
    hk = p["head"]
    return _conv(x, hk["kernel"], 1) + hk["bias"]


# ---------- initialisation aleatoire (bras temoin), memes formes que les poids publics ----------

def _lecun(key, shape, fan_in):
    return jax.random.normal(key, shape, jnp.float32) * np.float32(1.0 / np.sqrt(fan_in))


def _init_cnr(key, cin, cout, k, bias):
    d = {"conv": {"kernel": _lecun(key, (k, k, k, cin, cout), cin * k ** 3)},
         "norm_weight": jnp.ones((cout,), jnp.float32), "norm_bias": jnp.zeros((cout,), jnp.float32)}
    if bias:
        d["conv"]["bias"] = jnp.zeros((cout,), jnp.float32)
    return d


def init_params(seed):
    keys = iter(jax.random.split(jax.random.PRNGKey(seed), 64))
    p = {}
    cin = 1
    for i, (f, n) in enumerate(zip(FEATURES, BLOCKS)):
        for j in range(n):
            c0 = cin if j == 0 else f
            blk = {"conv1": _init_cnr(next(keys), c0, f, 3, True), "conv2": _init_cnr(next(keys), f, f, 3, True)}
            if c0 != f:
                blk["skip"] = _init_cnr(next(keys), c0, f, 1, False)
            p[f"enc{i}_{j}"] = blk
        cin = f
    for s in range(1, len(FEATURES)):
        cdeep, cskip = FEATURES[-s], FEATURES[-(s + 1)]
        p[f"up{s - 1}"] = {"kernel": _lecun(next(keys), (cdeep, 2, 2, 2, cskip), cdeep),
                           "bias": jnp.zeros((cskip,), jnp.float32)}
        p[f"dec{s - 1}"] = _init_cnr(next(keys), 2 * cskip, cskip, 3, True)
    p["head"] = {"kernel": _lecun(next(keys), (1, 1, 1, FEATURES[0], 1), FEATURES[0]),
                 "bias": jnp.zeros((1,), jnp.float32)}
    return {"params": p}


# ---------- poids publics : lecteur safetensors sans dependance + conversion ----------

_DT = {"F32": np.float32, "F16": np.float16, "BF16": None}


def read_safetensors(path, sha256=None):
    raw = open(path, "rb").read()
    if sha256 is not None:
        got = hashlib.sha256(raw).hexdigest()
        if got != sha256:
            raise ValueError(f"SHA-256 inattendu : {got}")
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if meta["dtype"] != "F32":
            raise ValueError(f"dtype non gere {meta['dtype']} pour {name}")
        a, b = meta["data_offsets"]
        out[name] = np.frombuffer(raw[base + a:base + b], dtype=np.float32).reshape(meta["shape"]).copy()
    return out


def _t_conv(w):  # (O,I,k,k,k) -> (k,k,k,I,O)
    return jnp.asarray(np.transpose(w, (2, 3, 4, 1, 0)))


def _c_cnr(sd, pre, bias):
    d = {"conv": {"kernel": _t_conv(sd[pre + ".conv.weight"])},
         "norm_weight": jnp.asarray(sd[pre + ".norm.weight"]),
         "norm_bias": jnp.asarray(sd[pre + ".norm.bias"])}
    if bias:
        d["conv"]["bias"] = jnp.asarray(sd[pre + ".conv.bias"])
    return d


def convert(sd):
    """Copie de model_jax.convert (lot C) sans import flax."""
    p = {}
    for i, n in enumerate(BLOCKS):
        for j in range(n):
            pre = f"shared_encoder.stages.{i}.blocks.{j}"
            blk = {"conv1": _c_cnr(sd, pre + ".conv1", True), "conv2": _c_cnr(sd, pre + ".conv2", True)}
            for k in ("skip.0", "skip.1"):
                if pre + "." + k + ".conv.weight" in sd:
                    blk["skip"] = _c_cnr(sd, pre + "." + k, False)
            p[f"enc{i}_{j}"] = blk
    for s in range(4):
        w = sd[f"shared_decoder.transpconvs.{s}.weight"]  # (I,O,2,2,2)
        p[f"up{s}"] = {"kernel": jnp.asarray(np.transpose(w, (0, 2, 3, 4, 1))),
                       "bias": jnp.asarray(sd[f"shared_decoder.transpconvs.{s}.bias"])}
        p[f"dec{s}"] = _c_cnr(sd, f"shared_decoder.stages.{s}.convs.0", True)
    p["head"] = {"kernel": _t_conv(sd["task_heads.ink.weight"]), "bias": jnp.asarray(sd["task_heads.ink.bias"])}
    return {"params": p}


def load_public(path, sha256=None):
    return convert(read_safetensors(path, sha256))


def count_params(params):
    return int(sum(np.prod(a.shape) for a in jax.tree_util.tree_leaves(params)))
