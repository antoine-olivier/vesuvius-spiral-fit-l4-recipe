"""Sprint TPU autonome (JAX pur, sans flax) : zero-shot + fine-tuning controle sur PHerc. 1667 w031 & w028.

Usage :
  python -X utf8 tpu_ink_sprint.py                  # run complet (TPU v5e1/v6e1 ou GPU/CPU)
  python -X utf8 tpu_ink_sprint.py --smoke-test     # verification CPU rapide sur donnees synthetiques

Modele : ink_paris4_3d_4.8um_gambiarra (model_pj.py, SHA-256 verifie).
Donnees :
  - w031 (train sup & ~val avec marge stricte 1 chunk autour de toute tuile touchant val ; eval sur val)
  - w028 (test generalisation inter-segments pur sur val)
Sortie : tpu_results.json (dans --out-dir, defaut dossier du script).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

WEIGHTS_URL = "https://huggingface.co/scrollprize/ink_paris4_3d_4.8um_gambiarra/resolve/main/model.safetensors"
WEIGHTS_SHA256 = "a3986efb473364251af075bbcfa1a982a21a08106d7a5d48b9e954dfeca1a433"
SEG_W031 = "w031_2025122323_2um"
SEG_W028 = "w028_20251208130119156_2um"
TILE_SZ = 128
Z_LAYERS = 64


def ensure_deps(smoke_test: bool) -> None:
    if smoke_test:
        return
    checks = [("optax", "optax"), ("numcodecs", "numcodecs"), ("zstandard", "zstandard"), ("PIL", "pillow")]
    missing = [pip_name for mod, pip_name in checks if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"[deps] pip install -q {' '.join(missing)}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def fetch_bytes(url: str, tries: int = 5, allow_404: bool = False) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": "tpu-ink-sprint/1.0"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if allow_404 and e.code == 404:
                return None
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def ensure_weights(cache_dir: Path) -> Path:
    p = cache_dir / "model.safetensors"
    if p.exists():
        got = sha256_file(p)
        if got == WEIGHTS_SHA256:
            print(f"[weights] cache OK ({got[:12]}...)", flush=True)
            return p
        print(f"[weights] SHA mismatch ({got}), re-downloading...", flush=True)
    print(f"[weights] downloading {WEIGHTS_URL}", flush=True)
    t0 = time.time()
    raw = fetch_bytes(WEIGHTS_URL)
    got = hashlib.sha256(raw).hexdigest()
    if got != WEIGHTS_SHA256:
        raise ValueError(f"SHA-256 poids inattendu : {got} != {WEIGHTS_SHA256}")
    p.write_bytes(raw)
    print(f"[weights] saved {len(raw) / 1e6:.1f} MB in {time.time() - t0:.1f}s (SHA OK)", flush=True)
    return p


def seg_root(seg: str) -> str:
    return f"https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/1667/{seg}/"


def mask_prefix(seg: str) -> str:
    return seg[:-4] if seg.endswith("_2um") else seg


def load_packed_masks(cache_dir: Path, seg: str) -> np.ndarray:
    """Telecharge les 3 masques .tif et les compacte en un seul uint8 (bit0=sup, bit1=val, bit2=lab)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None

    sdir = cache_dir / seg
    sdir.mkdir(parents=True, exist_ok=True)
    root = seg_root(seg)
    pfx = mask_prefix(seg)
    packed = None
    for bit, suffix in [(1, "supervision_mask_v2.tif"), (2, "validation_mask_v2.tif"), (4, "inklabels_v2.tif")]:
        fname = f"{pfx}_{suffix}"
        p = sdir / fname
        if not p.exists():
            print(f"[{seg}] downloading {fname}...", flush=True)
            p.write_bytes(fetch_bytes(root + fname))
        with Image.open(p) as im:
            arr = np.asarray(im)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if packed is None:
            packed = np.zeros(arr.shape, dtype=np.uint8)
        elif arr.shape != packed.shape:
            raise ValueError(f"{fname} shape {arr.shape} != {packed.shape}")
        packed[arr > 0] |= bit
        del arr
    return packed


def tile_stats_from_packed(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcule (sup_frac, val_any, sup_not_val_frac) par ligne de grille 128px (RAM borne)."""
    h, w = packed.shape
    ny, nx = h // TILE_SZ, w // TILE_SZ
    sup_t = np.zeros((ny, nx), dtype=np.float32)
    val_any = np.zeros((ny, nx), dtype=bool)
    sup_nv_t = np.zeros((ny, nx), dtype=np.float32)
    w_crop = nx * TILE_SZ
    for iy in range(ny):
        row = packed[iy * TILE_SZ:(iy + 1) * TILE_SZ, :w_crop]
        row = row.reshape(TILE_SZ, nx, TILE_SZ)
        sup_r = (row & 1) > 0
        val_r = (row & 2) > 0
        sup_t[iy] = sup_r.mean(axis=(0, 2))
        val_any[iy] = val_r.any(axis=(0, 2))
        sup_nv_t[iy] = (sup_r & (~val_r)).mean(axis=(0, 2))
    return sup_t, val_any, sup_nv_t


def dilate_1_chunk(mask_grid: np.ndarray) -> np.ndarray:
    """Marge stricte de 1 chunk (voisinage 8-connexe 3x3) autour de toute tuile True."""
    ny, nx = mask_grid.shape
    out = np.zeros_like(mask_grid, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            y0_dst, y1_dst = max(0, dy), ny + min(0, dy)
            x0_dst, x1_dst = max(0, dx), nx + min(0, dx)
            y0_src, y1_src = max(0, -dy), ny + min(0, -dy)
            x0_src, x1_src = max(0, -dx), nx + min(0, -dx)
            out[y0_dst:y1_dst, x0_dst:x1_dst] |= mask_grid[y0_src:y1_src, x0_src:x1_src]
    return out


def fetch_and_preprocess_tiles(seg: str, zarray: dict, coords: np.ndarray, workers: int = 16) -> np.ndarray:
    import numcodecs

    shape = zarray["shape"]
    chunks = zarray["chunks"]
    if chunks[1] != TILE_SZ or chunks[2] != TILE_SZ:
        raise ValueError(f"{seg}: chunks spatiaux inattendus {chunks} (attendu [*, {TILE_SZ}, {TILE_SZ}])")
    if shape[0] < Z_LAYERS:
        raise ValueError(f"{seg}: profondeur {shape[0]} < {Z_LAYERS}")

    cz = int(chunks[0])
    nz_chunks = math.ceil(Z_LAYERS / cz)
    dtype = np.dtype(zarray["dtype"])
    fill_value = zarray.get("fill_value", 0) or 0
    codec = numcodecs.get_codec(zarray["compressor"]) if zarray.get("compressor") else None
    sep = zarray.get("dimension_separator", ".")
    base = seg_root(seg) + f"{seg}.zarr/0/"

    def load_one(yx):
        iy, ix = int(yx[0]), int(yx[1])
        parts = []
        for iz in range(nz_chunks):
            raw = fetch_bytes(base + f"{iz}{sep}{iy}{sep}{ix}", allow_404=True)
            if raw is None:
                arr = np.full(chunks, fill_value, dtype=dtype)
            else:
                buf = codec.decode(raw) if codec is not None else raw
                arr = np.frombuffer(buf, dtype=dtype).reshape(chunks)
            parts.append(arr)
        v = np.concatenate(parts, axis=0)[:Z_LAYERS].astype(np.float32)
        lo, hi = np.percentile(v, 1), np.percentile(v, 99)
        v = np.clip((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return v.reshape(32, 2, 64, 2, 64, 2).mean(axis=(1, 3, 5)).astype(np.float32)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        xs = list(ex.map(load_one, coords))
    out = np.stack(xs, axis=0)
    print(f"[{seg}] fetched {len(coords)} tiles -> {out.shape} in {time.time() - t0:.1f}s", flush=True)
    return out


def extract_tile_masks(packed: np.ndarray, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(coords)
    lab = np.empty((n, TILE_SZ, TILE_SZ), dtype=bool)
    val = np.empty((n, TILE_SZ, TILE_SZ), dtype=bool)
    sup_nv = np.empty((n, TILE_SZ, TILE_SZ), dtype=bool)
    for idx, (iy, ix) in enumerate(coords):
        patch = packed[int(iy) * TILE_SZ:(int(iy) + 1) * TILE_SZ,
                       int(ix) * TILE_SZ:(int(ix) + 1) * TILE_SZ]
        lab[idx] = (patch & 4) > 0
        v = (patch & 2) > 0
        val[idx] = v
        sup_nv[idx] = ((patch & 1) > 0) & (~v)
    return lab, val, sup_nv


def pool_train_targets(lab_128: np.ndarray, sup_nv_128: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(lab_128)
    nv_cnt = sup_nv_128.reshape(n, 64, 2, 64, 2).sum(axis=(2, 4))
    ink_cnt = (lab_128 & sup_nv_128).reshape(n, 64, 2, 64, 2).sum(axis=(2, 4))
    mask_64 = (nv_cnt >= 2).astype(np.float32)
    y_64 = (ink_cnt / np.maximum(nv_cnt, 1)).astype(np.float32)
    return y_64, mask_64


def prepare_real_data(cache_dir: Path, n_train: int, n_val: int, n_test: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    meta = {}

    # --- w031 ---
    z_w031 = json.loads(fetch_bytes(seg_root(SEG_W031) + f"{SEG_W031}.zarr/0/.zarray"))
    packed_31 = load_packed_masks(cache_dir, SEG_W031)
    if packed_31.shape != tuple(z_w031["shape"][1:]):
        raise ValueError(f"w031 mask shape {packed_31.shape} != zarr {z_w031['shape'][1:]}")
    sup_t31, val_any31, sup_nv_t31 = tile_stats_from_packed(packed_31)
    forbidden_31 = dilate_1_chunk(val_any31)

    train_cand = np.argwhere((~forbidden_31) & (sup_nv_t31 >= 0.10))
    val_cand = np.argwhere(val_any31 & (sup_t31 >= 0.10))
    if len(val_cand) == 0:
        val_cand = np.argwhere(val_any31)
    if len(train_cand) == 0 or len(val_cand) == 0:
        raise RuntimeError(f"w031 candidats vides: train={len(train_cand)} val={len(val_cand)}")

    train_perm = rng.permutation(len(train_cand))[:min(n_train, len(train_cand))]
    val_perm = rng.permutation(len(val_cand))[:min(n_val, len(val_cand))]
    train_coords = train_cand[train_perm]
    val31_coords = val_cand[val_perm]

    # Verification stricte anti-fuite (marge >= 2 chunks de toute tuile touchant val)
    all_val_coords = np.argwhere(val_any31)
    for ty, tx in train_coords:
        d = np.maximum(np.abs(all_val_coords[:, 0] - ty), np.abs(all_val_coords[:, 1] - tx))
        if d.min() < 2:
            raise AssertionError(f"Fuite spatiale detectee sur train tile {(ty, tx)} (dist={d.min()})")

    lab31_tr, _, sup_nv31_tr = extract_tile_masks(packed_31, train_coords)
    lab31_val, val31_mask, _ = extract_tile_masks(packed_31, val31_coords)
    del packed_31

    x31_tr = fetch_and_preprocess_tiles(SEG_W031, z_w031, train_coords)
    x31_val = fetch_and_preprocess_tiles(SEG_W031, z_w031, val31_coords)
    y31_tr, m31_tr = pool_train_targets(lab31_tr, sup_nv31_tr)

    meta["w031"] = {
        "segment": SEG_W031,
        "zarray": {k: z_w031.get(k) for k in ("shape", "chunks", "dtype", "compressor", "dimension_separator")},
        "grid": list(sup_t31.shape),
        "val_touching_tiles_total": int(val_any31.sum()),
        "forbidden_margin_tiles": int(forbidden_31.sum()),
        "train_candidates": int(len(train_cand)),
        "train_selected": int(len(train_coords)),
        "val_candidates": int(len(val_cand)),
        "val_selected": int(len(val31_coords)),
        "leakage_check_passed": True,
    }

    # --- w028 (inter-segment pur) ---
    z_w028 = json.loads(fetch_bytes(seg_root(SEG_W028) + f"{SEG_W028}.zarr/0/.zarray"))
    packed_28 = load_packed_masks(cache_dir, SEG_W028)
    if packed_28.shape != tuple(z_w028["shape"][1:]):
        raise ValueError(f"w028 mask shape {packed_28.shape} != zarr {z_w028['shape'][1:]}")
    sup_t28, val_any28, _ = tile_stats_from_packed(packed_28)
    test_cand = np.argwhere(val_any28 & (sup_t28 >= 0.10))
    if len(test_cand) == 0:
        test_cand = np.argwhere(val_any28)
    test_perm = rng.permutation(len(test_cand))[:min(n_test, len(test_cand))]
    test_coords = test_cand[test_perm]
    lab28_val, val28_mask, _ = extract_tile_masks(packed_28, test_coords)
    del packed_28
    x28_val = fetch_and_preprocess_tiles(SEG_W028, z_w028, test_coords)

    meta["w028"] = {
        "segment": SEG_W028,
        "zarray": {k: z_w028.get(k) for k in ("shape", "chunks", "dtype", "compressor", "dimension_separator")},
        "grid": list(sup_t28.shape),
        "val_touching_tiles_total": int(val_any28.sum()),
        "test_candidates": int(len(test_cand)),
        "test_selected": int(len(test_coords)),
    }

    return {
        "x_train": x31_tr, "y_train": y31_tr, "m_train": m31_tr,
        "x_val31": x31_val, "lab_val31": lab31_val, "mask_val31": val31_mask,
        "x_val28": x28_val, "lab_val28": lab28_val, "mask_val28": val28_mask,
        "meta": meta,
    }


def make_synthetic_data(seed: int) -> dict:
    """Genere des tuiles synthetiques (encre correlee a un motif 3D) pour --smoke-test CPU."""
    rng = np.random.default_rng(seed)

    def gen_split(n: int):
        x = rng.normal(0.35, 0.08, size=(n, 32, 64, 64)).astype(np.float32)
        lab_128 = np.zeros((n, TILE_SZ, TILE_SZ), dtype=bool)
        val_128 = np.ones((n, TILE_SZ, TILE_SZ), dtype=bool)
        sup_128 = np.ones((n, TILE_SZ, TILE_SZ), dtype=bool)
        for i in range(n):
            yy, xx = np.mgrid[0:64, 0:64]
            cy, cx = rng.integers(14, 50, size=2)
            r = rng.uniform(8.0, 15.0)
            blob = ((yy - cy) ** 2 + (xx - cx) ** 2) < (r ** 2)
            x[i, 10:22, blob] += 0.45
            x[i] = np.clip(x[i], 0.0, 1.0)
            lab_128[i] = np.repeat(np.repeat(blob, 2, axis=0), 2, axis=1)
        return x, lab_128, val_128, sup_128

    x_tr, lab_tr, _, sup_tr = gen_split(16)
    y_tr, m_tr = pool_train_targets(lab_tr, sup_tr)
    x_v31, lab_v31, mask_v31, _ = gen_split(8)
    x_v28, lab_v28, mask_v28, _ = gen_split(8)
    return {
        "x_train": x_tr, "y_train": y_tr, "m_train": m_tr,
        "x_val31": x_v31, "lab_val31": lab_v31, "mask_val31": mask_v31,
        "x_val28": x_v28, "lab_val28": lab_v28, "mask_val28": mask_v28,
        "meta": {"synthetic": True, "n_train": 16, "n_val31": 8, "n_val28": 8},
    }


# ---------------- Metriques (alignees sur zeroshot_w016.py & score_pred_seg.py) ----------------

def f1_counts(pred: np.ndarray, y: np.ndarray) -> tuple[float, int, int, int]:
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    return 2.0 * tp / max(2 * tp + fp + fn, 1), tp, fp, fn


def avg_precision(score: np.ndarray, y: np.ndarray) -> float:
    o = np.argsort(-score, kind="stable")
    ys = y[o]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float((prec * ys).sum() / max(ys.sum(), 1))


def evaluate_probs(prob_128: np.ndarray, lab_128: np.ndarray, mask_128: np.ndarray) -> dict:
    s = prob_128[mask_128]
    y = lab_128[mask_128]
    fr = float(y.mean())
    floor = 2.0 * fr / (1.0 + fr) if fr > 0 else 0.0
    f05, tp, fp, fn = f1_counts(s > 0.5, y)
    grid = np.linspace(0.02, 0.98, 49)
    best_f1, best_t = max((f1_counts(s > t, y)[0], float(t)) for t in grid)
    ap = avg_precision(s, y)
    return {
        "n_px": int(len(s)),
        "ink_rate": fr,
        "floor_f1_all_ink": floor,
        "f1_at_0.5": f05,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "pos_rate_pred": float((s > 0.5).mean()),
        "best_f1_tuned": best_f1,
        "best_threshold": best_t,
        "average_precision": ap,
        "prob_mean": float(s.mean()),
        "above_floor_at_0.5": bool(f05 > floor),
    }


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Permutation sans point fixe (controle negatif au niveau tuile)."""
    if n <= 1:
        raise ValueError("n doit etre >= 2 pour permuter")
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--work-dir", default=str(HERE / "cache"))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--n-train", type=int, default=192)
    ap.add_argument("--n-val", type=int, default=96)
    ap.add_argument("--n-test", type=int, default=96)
    ap.add_argument("--steps", type=int, default=0, help="0 => 250 (ou 4 en smoke-test)")
    ap.add_argument("--overfit-steps", type=int, default=0, help="0 => 40 (ou 6 en smoke-test)")
    ap.add_argument("--batch", type=int, default=0, help="0 => 8 (ou 2 en smoke-test)")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    ensure_deps(args.smoke_test)

    import numpy as np  # noqa: F811
    import jax
    import jax.numpy as jnp
    from jax import lax
    import optax
    import model_pj

    t_global = time.time()
    backend = jax.default_backend()
    devices = [str(d) for d in jax.devices()]
    print(f"[jax] version={jax.__version__} backend={backend} devices={devices}", flush=True)

    batch_size = args.batch or (2 if args.smoke_test else 8)
    n_steps = args.steps or (4 if args.smoke_test else 250)
    overfit_steps = args.overfit_steps or (6 if args.smoke_test else 40)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        data = make_synthetic_data(args.seed)
        public_params = model_pj.init_params(7)
        weights_sha = "synthetic-smoke-test"
    else:
        w_path = ensure_weights(work_dir)
        public_params = model_pj.load_public(str(w_path), WEIGHTS_SHA256)
        weights_sha = WEIGHTS_SHA256
        data = prepare_real_data(work_dir, args.n_train, args.n_val, args.n_test, args.seed)

    n_params = model_pj.count_params(public_params)
    print(f"[model] params={n_params} train={data['x_train'].shape} val31={data['x_val31'].shape} val28={data['x_val28'].shape}", flush=True)

    # ---------------- Fonctions JIT ----------------
    # Note : model_pj._avg_pool utilise 0.0 (float32) dans lax.reduce_window, donc les tenseurs restent
    # en float32 et la precision MXU TPU est pilotee par jax.default_matmul_precision ("bfloat16" / "highest").
    train_precision = "bfloat16" if backend == "tpu" else "highest"
    compute_dtype = f"float32 (matmul={train_precision})"

    def make_predict_fn(matmul_prec: str):
        @jax.jit
        def _fwd(params, xb):
            with jax.default_matmul_precision(matmul_prec):
                return model_pj.apply(params, xb.astype(jnp.float32))[..., 0].max(axis=1)
        return _fwd

    fwd_f32 = make_predict_fn("highest")
    fwd_bf16 = make_predict_fn("bfloat16")

    def predict_dataset(params, x_np: np.ndarray, fwd_fn, bsize: int) -> tuple[np.ndarray, float, dict]:
        n = len(x_np)
        pad = (-n) % bsize
        x_in = np.concatenate([x_np, np.repeat(x_np[:1], pad, axis=0)], axis=0) if pad else x_np
        # Warmup compilation + cache avant chrono
        warm = jnp.asarray(x_in[:bsize])[..., None]
        fwd_fn(params, warm).block_until_ready()

        outs = []
        t0 = time.time()
        for i in range(0, len(x_in), bsize):
            xb = jnp.asarray(x_in[i:i + bsize])[..., None]
            yb = fwd_fn(params, xb)
            outs.append(np.asarray(yb))
        elapsed = time.time() - t0
        logits = np.concatenate(outs, axis=0)[:n]
        prob_64 = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
        prob_128 = np.repeat(np.repeat(prob_64, 2, axis=1), 2, axis=2)
        vox = n * 32 * 64 * 64
        perf = {
            "seconds": round(elapsed, 4),
            "tiles_per_s": round(n / max(elapsed, 1e-6), 2),
            "mvox_per_s": round((vox / 1e6) / max(elapsed, 1e-6), 2),
        }
        return prob_128, elapsed, perf

    # Augmentations vectorisees (flips 3 axes, rot90, contraste U(.65,1.5) p.8, gamma logU(.7,1.5) p.8)
    def aug_single(key, x, y, m):
        k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(key, 8)
        x = jnp.where(jax.random.bernoulli(k1, 0.5), x[::-1, :, :], x)

        fh = jax.random.bernoulli(k2, 0.5)
        x = jnp.where(fh, x[:, ::-1, :], x)
        y = jnp.where(fh, y[::-1, :], y)
        m = jnp.where(fh, m[::-1, :], m)

        fw = jax.random.bernoulli(k3, 0.5)
        x = jnp.where(fw, x[:, :, ::-1], x)
        y = jnp.where(fw, y[:, ::-1], y)
        m = jnp.where(fw, m[:, ::-1], m)

        rot_k = jax.random.randint(k4, (), 0, 4)
        x = lax.switch(rot_k, [lambda a: a,
                               lambda a: jnp.rot90(a, 1, axes=(1, 2)),
                               lambda a: jnp.rot90(a, 2, axes=(1, 2)),
                               lambda a: jnp.rot90(a, 3, axes=(1, 2))], x)
        y = lax.switch(rot_k, [lambda a: a,
                               lambda a: jnp.rot90(a, 1, axes=(0, 1)),
                               lambda a: jnp.rot90(a, 2, axes=(0, 1)),
                               lambda a: jnp.rot90(a, 3, axes=(0, 1))], y)
        m = lax.switch(rot_k, [lambda a: a,
                               lambda a: jnp.rot90(a, 1, axes=(0, 1)),
                               lambda a: jnp.rot90(a, 2, axes=(0, 1)),
                               lambda a: jnp.rot90(a, 3, axes=(0, 1))], m)

        do_c = jax.random.bernoulli(k5, 0.8)
        c_fac = jax.random.uniform(k6, (), minval=0.65, maxval=1.5)
        mu = x.mean()
        x_c = jnp.clip((x - mu) * c_fac + mu, 0.0, 1.0)
        x = jnp.where(do_c, x_c, x)

        do_g = jax.random.bernoulli(k7, 0.8)
        gam = jnp.exp(jax.random.uniform(k8, (), minval=math.log(0.7), maxval=math.log(1.5)))
        x_g = jnp.clip(x, 1e-6, 1.0) ** gam
        x = jnp.where(do_g, x_g, x)
        return x, y, m

    aug_batch = jax.vmap(aug_single, in_axes=(0, 0, 0, 0))

    def loss_from_batch(params, xb, yb, mb):
        with jax.default_matmul_precision(train_precision):
            logits = model_pj.apply(params, xb[..., None].astype(jnp.float32))[..., 0].max(axis=1)
        bce = optax.sigmoid_binary_cross_entropy(logits, yb)
        bce_mean = (bce * mb).sum() / jnp.maximum(mb.sum(), 1.0)
        prob = jax.nn.sigmoid(logits)
        inter = (prob * yb * mb).sum()
        denom = (prob * mb).sum() + (yb * mb).sum() + 1e-5
        soft_dice = (2.0 * inter + 1e-5) / denom
        loss = 0.5 * bce_mean + 0.5 * (1.0 - soft_dice)
        return loss, (soft_dice, bce_mean)

    trainer_cache = {}

    def get_trainer(lr: float, do_aug: bool):
        key = (float(lr), bool(do_aug))
        if key in trainer_cache:
            return trainer_cache[key]
        tx = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adamw(learning_rate=lr, weight_decay=1e-4),
        )

        @jax.jit
        def step_fn(params, opt_state, xb, yb, mb, rng_key):
            if do_aug:
                keys = jax.random.split(rng_key, xb.shape[0])
                xb_a, yb_a, mb_a = aug_batch(keys, xb, yb, mb)
            else:
                xb_a, yb_a, mb_a = xb, yb, mb
            (loss, (dice, bce)), grads = jax.value_and_grad(loss_from_batch, has_aux=True)(params, xb_a, yb_a, mb_a)
            updates, new_opt_state = tx.update(grads, opt_state, params)
            new_params = optax.apply_updates(params, updates)
            return new_params, new_opt_state, loss, dice, bce

        trainer_cache[key] = (tx, step_fn)
        return tx, step_fn

    # ---------------- Phase 1 : Zero-shot ----------------
    print("\n=== PHASE 1 : Zero-shot TPU ===", flush=True)
    p31_fwd, _, perf_31_f32 = predict_dataset(public_params, data["x_val31"], fwd_f32, batch_size)
    _, _, perf_31_bf16 = predict_dataset(public_params, data["x_val31"], fwd_bf16, batch_size)
    p31_rev, _, _ = predict_dataset(public_params, data["x_val31"][:, ::-1].copy(), fwd_f32, batch_size)

    p28_fwd, _, perf_28_f32 = predict_dataset(public_params, data["x_val28"], fwd_f32, batch_size)
    p28_rev, _, _ = predict_dataset(public_params, data["x_val28"][:, ::-1].copy(), fwd_f32, batch_size)

    zs_31_fwd = evaluate_probs(p31_fwd, data["lab_val31"], data["mask_val31"])
    zs_31_rev = evaluate_probs(p31_rev, data["lab_val31"], data["mask_val31"])
    zs_28_fwd = evaluate_probs(p28_fwd, data["lab_val28"], data["mask_val28"])
    zs_28_rev = evaluate_probs(p28_rev, data["lab_val28"], data["mask_val28"])

    print(f"[ZS w031 fwd] F1@0.5={zs_31_fwd['f1_at_0.5']:.4f} bestF1={zs_31_fwd['best_f1_tuned']:.4f} "
          f"AP={zs_31_fwd['average_precision']:.4f} floor={zs_31_fwd['floor_f1_all_ink']:.4f}", flush=True)
    print(f"[ZS w028 fwd] F1@0.5={zs_28_fwd['f1_at_0.5']:.4f} bestF1={zs_28_fwd['best_f1_tuned']:.4f} "
          f"AP={zs_28_fwd['average_precision']:.4f} floor={zs_28_fwd['floor_f1_all_ink']:.4f}", flush=True)
    print(f"[Throughput w031] f32={perf_31_f32} | bf16={perf_31_bf16}", flush=True)

    # ---------------- Phase 2 : Porte de surapprentissage ----------------
    print("\n=== PHASE 2 : Porte de surapprentissage ===", flush=True)
    ink_per_tile = (data["y_train"] * data["m_train"]).sum(axis=(1, 2))
    best_idx = np.argsort(-ink_per_tile)[:batch_size]
    xb_ov = jnp.asarray(data["x_train"][best_idx])
    yb_ov = jnp.asarray(data["y_train"][best_idx])
    mb_ov = jnp.asarray(data["m_train"][best_idx])

    ov_tx, ov_step = get_trainer(5e-4, do_aug=False)
    ov_params = model_pj.init_params(42)
    ov_opt = ov_tx.init(ov_params)
    ov_key = jax.random.PRNGKey(999)
    t_ov0 = time.time()
    last_dice = 0.0
    last_loss = 0.0
    for step in range(overfit_steps):
        ov_params, ov_opt, loss, dice, _ = ov_step(ov_params, ov_opt, xb_ov, yb_ov, mb_ov, ov_key)
        last_loss = float(loss)
        last_dice = float(dice)
    ov_logits = np.asarray(fwd_f32(ov_params, xb_ov[..., None]))
    ov_prob = 1.0 / (1.0 + np.exp(-ov_logits.astype(np.float64)))
    ov_m = data["m_train"][best_idx] > 0.5
    ov_y = data["y_train"][best_idx] >= 0.5
    ov_f1, _, _, _ = f1_counts(ov_prob[ov_m] > 0.5, ov_y[ov_m])
    ov_passed = (last_dice > 0.85) or (ov_f1 > 0.85)
    overfit_res = {
        "steps": overfit_steps,
        "batch_size": batch_size,
        "seconds": round(time.time() - t_ov0, 2),
        "final_loss": round(last_loss, 4),
        "final_soft_dice": round(last_dice, 4),
        "final_f1_at_0.5": round(ov_f1, 4),
        "passed_gt_0.85": bool(ov_passed),
    }
    print(f"[Overfit] {overfit_res}", flush=True)

    # ---------------- Phase 3 : 3 bras controles ----------------
    print("\n=== PHASE 3 : 3 bras controles ===", flush=True)
    n_tr = len(data["x_train"])
    rng_batches = np.random.default_rng(args.seed + 100)
    batch_schedule = rng_batches.integers(0, n_tr, size=(n_steps, batch_size))
    perm_neg = derangement(n_tr, np.random.default_rng(args.seed + 200))

    def run_arm(name: str, init_params, lr: float, y_src: np.ndarray, m_src: np.ndarray) -> dict:
        tx_arm, step_arm = get_trainer(lr, do_aug=True)
        params = jax.tree_util.tree_map(lambda a: a.copy(), init_params)
        opt_state = tx_arm.init(params)
        base_key = jax.random.PRNGKey(args.seed + 300)

        losses = []
        dices = []
        t0 = time.time()
        for s in range(n_steps):
            idx = batch_schedule[s]
            xb = jnp.asarray(data["x_train"][idx])
            yb = jnp.asarray(y_src[idx])
            mb = jnp.asarray(m_src[idx])
            k_step = jax.random.fold_in(base_key, s)
            params, opt_state, loss, dice, _ = step_arm(params, opt_state, xb, yb, mb, k_step)
            if s == 0 or (s + 1) % max(1, n_steps // 5) == 0 or s == n_steps - 1:
                l_val = float(loss)
                d_val = float(dice)
                losses.append((s + 1, round(l_val, 4)))
                dices.append((s + 1, round(d_val, 4)))
                print(f"[{name}] step {s + 1}/{n_steps} loss={l_val:.4f} soft_dice={d_val:.4f}", flush=True)
        # Synchronisation TPU avant fin chrono
        jax.tree_util.tree_leaves(params)[0].block_until_ready()
        train_s = time.time() - t0

        p31, _, _ = predict_dataset(params, data["x_val31"], fwd_f32, batch_size)
        p28, _, _ = predict_dataset(params, data["x_val28"], fwd_f32, batch_size)
        ev31 = evaluate_probs(p31, data["lab_val31"], data["mask_val31"])
        ev28 = evaluate_probs(p28, data["lab_val28"], data["mask_val28"])
        print(f"[{name} EVAL] w031 F1@0.5={ev31['f1_at_0.5']:.4f} AP={ev31['average_precision']:.4f} | "
              f"w028 F1@0.5={ev28['f1_at_0.5']:.4f} AP={ev28['average_precision']:.4f}", flush=True)
        return {
            "lr": lr,
            "steps": n_steps,
            "batch_size": batch_size,
            "train_seconds": round(train_s, 2),
            "steps_per_s": round(n_steps / max(train_s, 1e-6), 2),
            "loss_trace": losses,
            "dice_trace": dices,
            "eval_w031_val": ev31,
            "eval_w028_val_intersegment": ev28,
        }

    arms = {
        "arm_a_paris4_transfer": run_arm("ArmA_Paris4", public_params, 1e-4, data["y_train"], data["m_train"]),
        "arm_b_random_scratch": run_arm("ArmB_Scratch", model_pj.init_params(42), 3e-4, data["y_train"], data["m_train"]),
        "arm_c_permuted_neg": run_arm("ArmC_PermNeg", public_params, 1e-4, data["y_train"][perm_neg], data["m_train"][perm_neg]),
    }

    results = {
        "smoke_test": bool(args.smoke_test),
        "jax_version": jax.__version__,
        "backend": backend,
        "devices": devices,
        "weights_sha256": weights_sha,
        "n_params": n_params,
        "compute_dtype_train": str(compute_dtype),
        "seed": args.seed,
        "data_meta": data["meta"],
        "throughput_w031_val": {"float32": perf_31_f32, "bfloat16": perf_31_bf16},
        "throughput_w028_val": {"float32": perf_28_f32},
        "phase1_zeroshot": {
            "w031_val_forward": zs_31_fwd,
            "w031_val_reversed_diag": zs_31_rev,
            "w028_val_forward": zs_28_fwd,
            "w028_val_reversed_diag": zs_28_rev,
        },
        "phase2_overfit_gate": overfit_res,
        "phase3_arms": arms,
        "total_wall_seconds": round(time.time() - t_global, 2),
    }

    out_name = "tpu_results_smoke.json" if args.smoke_test else "tpu_results.json"
    out_path = out_dir / out_name
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE] wrote {out_path} in {results['total_wall_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
