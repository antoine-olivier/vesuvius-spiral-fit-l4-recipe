import json
import os
import statistics
import sys
import time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", str(CACHE_DIR / "triton"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(CACHE_DIR / "inductor"))
os.environ["TEMP"] = str(CACHE_DIR / "tmp")
os.environ["TMP"] = str(CACHE_DIR / "tmp")
(CACHE_DIR / "tmp").mkdir(parents=True, exist_ok=True)

import torch
from torch.profiler import ProfilerActivity, profile


def make_realistic_param_specs():
    """20 parameter shapes representative of fit_spiral.py / transforms.py / flow_fields.py."""
    return [
        ("dr_per_winding_logit", ()),
        ("linear_logits", (128, 2, 2)),
        ("gap_expander.logits", (1, 1, 128, 320)),
        ("flow_field.flows.0", (2, 3, 32, 64, 64)),
        ("flow_field.flows.1", (2, 3, 64, 128, 128)),
        ("aux_scale_0", (1,)),
        ("aux_scale_1", (16,)),
        ("aux_bias_0", (64,)),
        ("aux_vec_0", (128, 4)),
        ("aux_vec_1", (128, 8)),
        ("aux_mat_0", (32, 32)),
        ("aux_mat_1", (64, 64)),
        ("aux_grid_0", (1, 3, 16, 32, 32)),
        ("aux_grid_1", (1, 3, 32, 32, 32)),
        ("aux_grid_2", (1, 2, 64, 64)),
        ("aux_grid_3", (1, 1, 128, 64)),
        ("aux_scalar_a", ()),
        ("aux_scalar_b", ()),
        ("aux_small_0", (8, 2, 2)),
        ("aux_small_1", (256, 3)),
    ]


def build_state(specs, device, seed=1234, inject_nonfinite=False):
    g = torch.Generator(device="cpu").manual_seed(seed)
    named_params = []
    base_grads = []
    for i, (name, shape) in enumerate(specs):
        p = torch.zeros(shape, device=device, dtype=torch.float32)
        if len(shape) == 0:
            grad_cpu = torch.tensor(0.25 * (i + 1) - 1.0, dtype=torch.float32)
        else:
            grad_cpu = torch.randn(shape, generator=g, dtype=torch.float32)
        if i == 5 and len(shape) >= 1:
            grad_cpu.view(-1)[0] = -0.0
        if i == 6 and len(shape) >= 1:
            grad_cpu.view(-1)[0] = 1e38
            grad_cpu.view(-1)[1] = -1e38
        grad = grad_cpu.to(device)
        if inject_nonfinite:
            if i == 0:
                grad.fill_(float("nan"))
            elif i == 1:
                grad.view(-1)[0] = float("inf")
                grad.view(-1)[-1] = float("-inf")
            elif i == 4:
                mid = grad.numel() // 2
                grad.view(-1)[mid] = float("nan")
                grad.view(-1)[mid + 1] = float("-inf")
            elif i == 11:
                grad.view(-1)[-1] = float("inf")
        p.grad = grad
        named_params.append((name, p))
        base_grads.append(grad.clone())
    nonfinite_steps = torch.zeros((), device=device, dtype=torch.float32)
    nonfinite_by_param = {
        name: torch.zeros((), device=device, dtype=torch.float32)
        for name, _ in named_params
    }
    return named_params, base_grads, nonfinite_steps, nonfinite_by_param


def sanitize_villa_baseline(named_params, nonfinite_steps, nonfinite_by_param):
    step_had_nonfinite = torch.zeros((), dtype=torch.bool, device=nonfinite_steps.device)
    for name, p in named_params:
        if p.grad is not None:
            grad_min, grad_max = torch.aminmax(p.grad)
            param_nonfinite = ~(torch.isfinite(grad_min) & torch.isfinite(grad_max))
            step_had_nonfinite |= param_nonfinite
            nonfinite_by_param[name] += param_nonfinite.to(nonfinite_steps.dtype)
            torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
    nonfinite_steps += step_had_nonfinite.to(nonfinite_steps.dtype)


def sanitize_foreach_nosync(named_params, nonfinite_steps, nonfinite_by_param):
    grads = []
    counters = []
    for name, p in named_params:
        if p.grad is not None:
            grads.append(p.grad)
            counters.append(nonfinite_by_param[name])
    if not grads:
        return
    norms = torch.stack(torch._foreach_norm(grads, ord=float("inf")))
    nonfinite = (~torch.isfinite(norms)).to(nonfinite_steps.dtype)
    step_had_nonfinite = nonfinite.max()
    torch._foreach_add_(
        [*counters, nonfinite_steps],
        [*nonfinite.unbind(), step_had_nonfinite],
    )
    for g in grads:
        torch.nan_to_num_(g, nan=0.0, posinf=0.0, neginf=0.0)


def sanitize_foreach_cond_sync(named_params, nonfinite_steps, nonfinite_by_param):
    grads = []
    counters = []
    for name, p in named_params:
        if p.grad is not None:
            grads.append(p.grad)
            counters.append(nonfinite_by_param[name])
    if not grads:
        return
    norms = torch.stack(torch._foreach_norm(grads, ord=float("inf")))
    nonfinite_bool = ~torch.isfinite(norms)
    nonfinite = nonfinite_bool.to(nonfinite_steps.dtype)
    step_had_nonfinite = nonfinite.max()
    torch._foreach_add_(
        [*counters, nonfinite_steps],
        [*nonfinite.unbind(), step_had_nonfinite],
    )
    if bool(step_had_nonfinite.item()):
        bad_indices = torch.nonzero(nonfinite_bool, as_tuple=False).view(-1).tolist()
        for idx in bad_indices:
            torch.nan_to_num_(grads[idx], nan=0.0, posinf=0.0, neginf=0.0)


def verify_bit_exact(specs, device):
    variants = {
        "foreach_nosync": sanitize_foreach_nosync,
        "foreach_cond_sync": sanitize_foreach_cond_sync,
    }
    report = {}
    for case_name, inject in [("nominal_finite", False), ("positive_nonfinite", True)]:
        ref_named, base_grads, ref_steps, ref_by = build_state(
            specs, device, seed=42, inject_nonfinite=inject
        )
        sanitize_villa_baseline(ref_named, ref_steps, ref_by)

        for vname, fn in variants.items():
            cand_named, _, cand_steps, cand_by = build_state(
                specs, device, seed=42, inject_nonfinite=inject
            )
            fn(cand_named, cand_steps, cand_by)

            assert torch.equal(
                ref_steps.view(torch.uint32), cand_steps.view(torch.uint32)
            ), f"{case_name}/{vname}: nonfinite_steps mismatch {ref_steps.item()} vs {cand_steps.item()}"

            for (rname, rp), (cname, cp) in zip(ref_named, cand_named):
                assert rname == cname
                assert torch.equal(
                    ref_by[rname].view(torch.uint32), cand_by[cname].view(torch.uint32)
                ), f"{case_name}/{vname}/{rname}: counter mismatch"
                assert torch.equal(
                    rp.grad.view(torch.uint32), cp.grad.view(torch.uint32)
                ), f"{case_name}/{vname}/{rname}: grad bits mismatch"

            report.setdefault(vname, {})[case_name] = {
                "bit_exact": True,
                "nonfinite_steps": int(cand_steps.item()),
                "nonfinite_params": [
                    n for n, c in cand_by.items() if int(c.item()) > 0
                ],
            }
    return report


def count_cuda_launches(fn, named_params, base_grads, nonfinite_steps, nonfinite_by_param):
    # Reset grads without recording in profiler
    for (_, p), bg in zip(named_params, base_grads):
        p.grad.copy_(bg)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn(named_params, nonfinite_steps, nonfinite_by_param)
        torch.cuda.synchronize()

    cuda_events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    # Also inspect key_averages for cuda_time_total > 0
    return {
        "cuda_kernel_events": len(cuda_events),
        "sample_kernels": [e.name for e in cuda_events[:12]],
    }


def benchmark_sanitize(specs, device, iters=500, warmup=50):
    variants = [
        ("villa_baseline", sanitize_villa_baseline),
        ("foreach_nosync", sanitize_foreach_nosync),
        ("foreach_cond_sync", sanitize_foreach_cond_sync),
    ]
    out = {}
    for inject_label, inject in [("nominal_finite", False), ("with_nonfinite", True)]:
        out[inject_label] = {}
        for vname, fn in variants:
            named_params, base_grads, nonfinite_steps, nonfinite_by_param = build_state(
                specs, device, seed=99, inject_nonfinite=inject
            )
            # Warmup
            for _ in range(warmup):
                if inject:
                    for (_, p), bg in zip(named_params, base_grads):
                        p.grad.copy_(bg)
                fn(named_params, nonfinite_steps, nonfinite_by_param)
            torch.cuda.synchronize()

            times_ms = []
            for _ in range(iters):
                if inject:
                    for (_, p), bg in zip(named_params, base_grads):
                        p.grad.copy_(bg)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn(named_params, nonfinite_steps, nonfinite_by_param)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                times_ms.append((t1 - t0) * 1000.0)

            launches = count_cuda_launches(
                fn, named_params, base_grads, nonfinite_steps, nonfinite_by_param
            )
            times_sorted = sorted(times_ms)
            out[inject_label][vname] = {
                "median_ms": round(statistics.median(times_ms), 4),
                "p10_ms": round(times_sorted[int(0.10 * iters)], 4),
                "p90_ms": round(times_sorted[int(0.90 * iters)], 4),
                "mean_ms": round(statistics.mean(times_ms), 4),
                **launches,
            }
    return out


def expm_2x2_eager(L):
    a, b = L[..., 0, 0], L[..., 0, 1]
    c, d = L[..., 1, 0], L[..., 1, 1]
    m = 0.5 * (a + d)
    s2 = (0.5 * (a - d)) ** 2 + b * c
    small = s2.abs() < 1e-8
    s = torch.where(small, torch.ones_like(s2), s2).abs().sqrt()
    pos = s2 >= 0
    cosh_term = torch.where(small, 1.0 + s2 / 2.0, torch.where(pos, torch.cosh(s), torch.cos(s)))
    sinc_term = torch.where(small, 1.0 + s2 / 6.0, torch.where(pos, torch.sinh(s), torch.sin(s)) / s)
    em = torch.exp(m)
    f_diag = em * cosh_term
    f_off = em * sinc_term
    return torch.stack([
        f_diag + f_off * (a - m),
        f_off * b,
        f_off * c,
        f_diag + f_off * (d - m),
    ], dim=-1).view(*L.shape)


def benchmark_expm_2x2(device, iters=500, warmup=50):
    L_base = torch.randn((1, 65536, 2, 2), device=device, dtype=torch.float32) * 0.2

    def run_fwd(fn, x):
        return fn(x)

    def run_fwd_bwd(fn, x):
        y = fn(x)
        loss = y.sum()
        loss.backward()
        x.grad = None
        return y

    results = {"shape": list(L_base.shape)}

    # Eager fwd + fwd_bwd
    for mode_name, runner, req_grad in [
        ("fwd_only", run_fwd, False),
        ("fwd_bwd", run_fwd_bwd, True),
    ]:
        x = L_base.clone().detach().requires_grad_(req_grad)
        for _ in range(warmup):
            runner(expm_2x2_eager, x)
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            runner(expm_2x2_eager, x)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            runner(expm_2x2_eager, x)
            torch.cuda.synchronize()
        cuda_ev = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        results[f"eager_{mode_name}"] = {
            "median_ms": round(statistics.median(times), 4),
            "cuda_kernel_events": len(cuda_ev),
        }

    # Compiled
    try:
        import importlib
        importlib.import_module("torch._functorch.config").donated_buffer = False
        expm_compiled = torch.compile(expm_2x2_eager, dynamic=True)

        x_ref = L_base.clone().detach().requires_grad_(True)
        y_ref = expm_2x2_eager(x_ref)
        y_ref.sum().backward()

        x_cmp = L_base.clone().detach().requires_grad_(True)
        # Warmup compilation
        for _ in range(warmup):
            x_cmp.grad = None
            y_cmp = expm_compiled(x_cmp)
            y_cmp.sum().backward()
        torch.cuda.synchronize()

        x_cmp.grad = None
        y_cmp = expm_compiled(x_cmp)
        y_cmp.sum().backward()
        torch.cuda.synchronize()
        fwd_max_diff = float((y_ref - y_cmp).abs().max().item())
        bwd_max_diff = float((x_ref.grad - x_cmp.grad).abs().max().item())

        results["compile_status"] = "supported"
        results["compile_max_abs_diff_fwd"] = fwd_max_diff
        results["compile_max_abs_diff_bwd"] = bwd_max_diff

        for mode_name, runner, req_grad in [
            ("fwd_only", run_fwd, False),
            ("fwd_bwd", run_fwd_bwd, True),
        ]:
            x = L_base.clone().detach().requires_grad_(req_grad)
            for _ in range(warmup):
                runner(expm_compiled, x)
            torch.cuda.synchronize()
            times = []
            for _ in range(iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                runner(expm_compiled, x)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1000.0)
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                runner(expm_compiled, x)
                torch.cuda.synchronize()
            cuda_ev = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            results[f"compiled_{mode_name}"] = {
                "median_ms": round(statistics.median(times), 4),
                "cuda_kernel_events": len(cuda_ev),
            }
    except Exception as e:
        results["compile_status"] = "failed"
        results["compile_error"] = f"{type(e).__name__}: {e}"

    return results


def main():
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    specs = make_realistic_param_specs()

    bit_exact_report = verify_bit_exact(specs, device)
    print("Bit-exact verification PASSED:", json.dumps(bit_exact_report, indent=2))

    sanitize_bench = benchmark_sanitize(specs, device, iters=500, warmup=50)
    print("Sanitize benchmark:", json.dumps(sanitize_bench, indent=2))

    expm_bench = benchmark_expm_2x2(device, iters=500, warmup=50)
    print("expm_2x2 benchmark:", json.dumps(expm_bench, indent=2))

    payload = {
        "env": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(0),
            "num_param_tensors": len(specs),
            "total_param_elements": sum(
                int(torch.Size(s).numel()) for _, s in specs
            ),
            "iters": 500,
            "warmup": 50,
        },
        "bit_exact_verification": bit_exact_report,
        "sanitize_nonfinite_grads": sanitize_bench,
        "expm_2x2": expm_bench,
    }
    out_path = OUT_DIR / "results_rtx3070.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
