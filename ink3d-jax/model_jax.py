"""JAX/Flax (linen) port of the residual 3D U-Net ink_paris4_3d_4.8um_gambiarra.

NDHWC layout. The weights come from model.safetensors (names identical to the PyTorch reference).
Conv: (O,I,k,k,k) -> (k,k,k,I,O). ConvTranspose 2/2: (I,O,2,2,2) -> (I,2,2,2,O), exact through
einsum (kernel = stride, no overlap).
"""
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np

FEATURES = [32, 64, 128, 256, 320]
BLOCKS = [1, 2, 2, 2, 2]
STRIDES = [1, 2, 2, 2, 2]
EPS = 1e-5


class CNR(nn.Module):
    cout: int
    k: int
    stride: int
    bias: bool
    act: bool

    @nn.compact
    def __call__(self, x):
        p = (self.k - 1) // 2
        x = nn.Conv(self.cout, (self.k,) * 3, strides=(self.stride,) * 3, padding=[(p, p)] * 3,
                    use_bias=self.bias, name="conv")(x)
        # Affine InstanceNorm3d: statistics per sample and per channel over D,H,W (biased variance)
        mean = x.mean(axis=(1, 2, 3), keepdims=True)
        var = ((x - mean) ** 2).mean(axis=(1, 2, 3), keepdims=True)
        x = (x - mean) * jax.lax.rsqrt(var + EPS)
        c = x.shape[-1]
        w = self.param("norm_weight", nn.initializers.ones, (c,))
        b = self.param("norm_bias", nn.initializers.zeros, (c,))
        x = x * w + b
        return nn.leaky_relu(x, 0.01) if self.act else x


def avg_pool(x, s):
    return nn.avg_pool(x, (s,) * 3, strides=(s,) * 3, padding="VALID")


class BasicBlockD(nn.Module):
    cin: int
    cout: int
    stride: int

    @nn.compact
    def __call__(self, x):
        r = x
        if self.stride != 1:
            r = avg_pool(r, self.stride)
        if self.cin != self.cout:
            r = CNR(self.cout, 1, 1, False, False, name="skip")(r)
        out = CNR(self.cout, 3, self.stride, True, True, name="conv1")(x)
        out = CNR(self.cout, 3, 1, True, False, name="conv2")(out)
        return nn.leaky_relu(out + r, 0.01)


class ConvT(nn.Module):
    cout: int

    @nn.compact
    def __call__(self, x):
        cin = x.shape[-1]
        w = self.param("kernel", nn.initializers.lecun_normal(), (cin, 2, 2, 2, self.cout))
        b = self.param("bias", nn.initializers.zeros, (self.cout,))
        y = jnp.einsum("ndhwc,cabeo->ndahbweo", x, w)
        n, d, _, h, _, wd, _, o = y.shape
        return y.reshape(n, d * 2, h * 2, wd * 2, o) + b


class Net(nn.Module):
    @nn.compact
    def __call__(self, x):  # x : (N, D, H, W, 1)
        skips = []
        cin = 1
        for i, (f, n, s) in enumerate(zip(FEATURES, BLOCKS, STRIDES)):
            for j in range(n):
                x = BasicBlockD(cin if j == 0 else f, f, s if j == 0 else 1, name=f"enc{i}_{j}")(x)
            cin = f
            skips.append(x)
        for s in range(1, len(FEATURES)):
            skip_c = FEATURES[-(s + 1)]
            x = ConvT(skip_c, name=f"up{s - 1}")(x)
            x = jnp.concatenate([x, skips[-(s + 1)]], axis=-1)
            x = CNR(skip_c, 3, 1, True, True, name=f"dec{s - 1}")(x)
        return nn.Conv(1, (1, 1, 1), use_bias=True, name="head")(x)


def _conv(w):  # (O,I,k,k,k) -> (k,k,k,I,O)
    return jnp.asarray(np.transpose(w, (2, 3, 4, 1, 0)))


def _cnr(sd, pre, bias):
    d = {"conv": {"kernel": _conv(sd[pre + ".conv.weight"])},
         "norm_weight": jnp.asarray(sd[pre + ".norm.weight"]),
         "norm_bias": jnp.asarray(sd[pre + ".norm.bias"])}
    if bias:
        d["conv"]["bias"] = jnp.asarray(sd[pre + ".conv.bias"])
    return d


def convert(sd):
    """sd: dict name -> float32 ndarray (model.safetensors). Returns the Flax params."""
    p = {}
    for i, n in enumerate(BLOCKS):
        for j in range(n):
            pre = f"shared_encoder.stages.{i}.blocks.{j}"
            blk = {"conv1": _cnr(sd, pre + ".conv1", True), "conv2": _cnr(sd, pre + ".conv2", True)}
            for k in ("skip.0", "skip.1"):
                if pre + "." + k + ".conv.weight" in sd:
                    blk["skip"] = _cnr(sd, pre + "." + k, False)
            p[f"enc{i}_{j}"] = blk
    for s in range(4):
        w = sd[f"shared_decoder.transpconvs.{s}.weight"]  # (I,O,2,2,2)
        p[f"up{s}"] = {"kernel": jnp.asarray(np.transpose(w, (0, 2, 3, 4, 1))),
                       "bias": jnp.asarray(sd[f"shared_decoder.transpconvs.{s}.bias"])}
        p[f"dec{s}"] = _cnr(sd, f"shared_decoder.stages.{s}.convs.0", True)
    p["head"] = {"kernel": _conv(sd["task_heads.ink.weight"]), "bias": jnp.asarray(sd["task_heads.ink.bias"])}
    return {"params": p}


def load_params(path):
    from safetensors.numpy import load_file
    return convert(load_file(str(path)))
