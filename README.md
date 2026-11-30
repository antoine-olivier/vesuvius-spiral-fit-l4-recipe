# Running the official spiral fitter on one rented L4 GPU: a measured recipe, a store-sharding workaround, and what limits throughput

Vesuvius Challenge Progress Prize submission, November 2026. Antoine Olivier, independent researcher.

This repository holds the recipe scripts, the run logs and profiles, and the analysis scripts that recompute the reported figures from those logs. [`MAP.md`](MAP.md) maps each number below to its command and input file, and says which statements cannot be reproduced from this repository.

## Abstract

We make the official `spiral-fitting` pipeline (Vesuvius Challenge `villa` repository, pinned at commit `0bddf27`) reproducible on one rented Colab L4 GPU and measure what limits it. On PHerc. Paris 4 (first 100,000 of 931,104 fibers; z in [7000, 7200); 33,355 strips), setup before optimization takes about 29 minutes on an L4 versus 109 on a T4. We locate a hang with sharded native stores (`shards > 1`) and give a single-shard workaround (import in 17 s). Public predicted normals raise satisfied fibers from 9.6% to 14.8% (+54.6% relative) in FP64, at 27% lower throughput. FP32 gives no throughput gain (19.84 vs 19.80 it/s, 3 seeds) and equal satisfaction, but a higher umbilicus loss in 3 of 3 seeds. About 1,465 kernels per step keep the GPU only about 28% busy: the fit is host-launch-bound (estimate). We add a 3D throughput probe and a JAX/Flax port of the 3D ink model (max logit deviation 1.11e-4). Scope: fibers only, one window, one scroll.

## Method card

| Item | Value |
| --- | --- |
| Code | `villa` repository at commit `0bddf27`, directory `spiral-fitting`; Python 3.14 environment (`uv sync --locked`) |
| Data | Public PHerc. Paris 4 spiral inputs (`dl.ash2txt.org`); fibers only (no patches); first 100,000 fibers of 931,104; public predicted normals `las_008_nx` (9.6 GiB) when stated |
| Window | z in [7000, 7200) at full resolution (our reading of `z_fit = z_AFV / 4`, consistent with the 37,895 fibers that cross it); 33,355 strips; 166,543 strip points |
| Hardware | Colab L4 (12 vCPU, 24 GB VRAM) for the matrix, seeds and profiles; Colab T4 for the first calibration |
| Runs | 10,001 optimizer steps each for the matrix and the seeds (profiling runs are shorter); 2x2 (normals x FP64/FP32) with seed 1; seeds 2 and 3 repeated with normals |
| Throughput | Steady-state it/s from the `PROGRESS` log lines, iteration >= 2000 to the last one (excludes the JIT warm-up) |
| Quality | "Satisfied" unattached fibers (of 33,355) and satisfied points (of 166,543) at step 10,000, as logged by the fitter |
| Not obtained | No H100 or A100 was assigned for the runs reported here (3 of 3 requests refused for each during the fit campaign) |

## Main results

1. **Recipe.** Dependencies, build of the import tool, input download, import and window check take 1,757 s (29 min) on an L4 and 6,523 s (109 min) on a T4. The L4 figure includes the 144 s download of the predicted normals, which the T4 figure does not, so the comparison is conservative. The difference most likely comes from the vCPU count (12 vs 2), not the GPU (inferred, not isolated).
2. **Sharding hang and workaround.** A sharded native store blocks in `store.selected_inputs` (`object_store_inputs.py:839`), down to `StoreReader.cpp:25` (`objectsAtVersions`): with `shards: 32` for more than 20 minutes (run stopped), with `shards: 16` still blocked when stopped after 6 minutes (5,000-fiber test). A single-shard store (`shards: 1`) imports 100,000 fibers in 17 s on the L4 (32 s on the T4) and unblocks every fit. This is a diagnosis and a workaround, not an upstream fix; we have not filed an upstream issue.
3. **Predicted normals.** Satisfied fibers 3,197 -> 4,941 of 33,355 (9.6% -> 14.8%, +54.6% relative) and satisfied points 32.4% -> 38.1% in FP64; `dense_normals` loss 25.27 -> 5.91 over the run with normals (first to last logged value); throughput 27.40 -> 19.90 it/s (-27%). The no-normals baseline is a single seed; the seed-to-seed standard deviation (0.2-0.4 point, measured with normals) is far smaller than the 5.2-point gap.
4. **FP32 versus FP64** (with normals, 3 seeds, mean +/- standard deviation): satisfied fibers 14.99 +/- 0.37% vs 15.01 +/- 0.22%; satisfied points 37.89 +/- 0.18% vs 38.06 +/- 0.32%; steady throughput 19.84 +/- 0.22 vs 19.80 +/- 0.13 it/s. `umbilicus_loss` is higher with FP32 in 3 of 3 seeds (0.0157 +/- 0.0081 vs 0.0066 +/- 0.0018; all values < 0.025). Verdict: no throughput gain at 200 slices, so we do not propose an FP32 pull request (the switch already exists upstream, `devices.py:66`). Zero non-finite gradient steps in 8 of 8 runs.
5. **Bottleneck.** Stack sampling: the main thread uses 58% of one core and the whole process 0.97 core. GPU utilization averages 28-30% over the three runs with a clean fit window (medians 31-35%). Kernel profile (steps 305-307): about 1,465 kernels per step, median 1.3 us, GPU busy 10-11 ms of 61-64 ms per step with the profiler on (profiler-inflated; about 10.5 ms of 36.8 ms, 28%, without it), blocking synchronizations 0.2 ms. The step is limited by launch cost on the host; a faster GPU would not help (estimate, never tested on an H100); untested levers: kernel fusion, `torch.compile`, CUDA graphs.
6. **3D throughput probe** (volume 128^3, batch 2, bf16): TPU v6e1 is 6.03x an L4 on a 3D ViT (85.84 M parameters, remat on all machines) and 1.38x on a 3D Conv net (25.19 M, no remat on v6e1 and L4). TPU v5e1 is 2.26x and 0.75x, but its Conv run needed remat (out of memory without it) while the L4 run did not, so the 0.75x is not like-for-like. Cost per step, estimated from the Colab usage rates we observed (v6e1 6.09 compute units/h; L4 2.33 measured on weekend runs or 1.94 in an earlier pilot): about 0.43x (or 0.52x) the L4 cost on the ViT, about 1.9x (or 2.3x) on the Conv net, so the TPU is cheaper per step only for the ViT.
7. **3D ink model in JAX/Flax.** `ink_paris4_3d_4.8um_gambiarra` (MIT, 24,500,769 parameters) ported to JAX/Flax; max absolute logit deviation 1.11e-4 over 5 random 64^3 inputs against our PyTorch transcription of the villa sources; negative control 0.27.

## Limits and reservations

- **Scope.** Fibers only (100,000 of 931,104), one 200-slice window, one scroll, no patches; not a full-scroll fit.
- **Seeds.** n = 3 per precision; the no-normals baseline has one seed. One window only.
- **Precision gain.** Zero at 200 slices on an L4; a larger window or another GPU may differ.
- **Loss values.** The final total loss is not comparable across seeds (it is dominated by sharp spikes of `unattached_pcl_radius_loss`, seed-dependent, not precision-dependent); we report satisfaction and the normals loss instead.
- **Host-bound claim.** Measured on three profiled steps, one seed, FP64, no normals; "a larger GPU would not help" is an estimate.
- **Ink port.** Parity is against our own PyTorch transcription of the villa sources, not against the villa `NetworkFromConfig` class itself.
- **Cost probe.** The cost ratios in point 6 are derived from usage rates observed on single runs, not from a controlled billing test. The v5e1 Conv result uses remat, the L4 and v6e1 ones do not; v6e1 float32 and A100 were not measured.
- **Upstream.** The sharding issue is not reported upstream; no pull request is proposed.
- **Not reproducible from this repository.** Source-line references into `villa`, the Colab allocation and usage rates, the T4 vCPU count, the 931,104 total, the store of the `shards: 16` test and the parameter count of the ink weights are statements or inputs, not recomputed here. The JAX parity test was not rerun for this repository (the stored result is re-read). `MAP.md` lists each case.
- **Prior work.** A July 2026 submission, `spiral-fit-consumer-gpu`, replaces the sparse GPU cache and the point-to-patch link step to run the fitter on a 12 GB consumer GPU; its README does not address FP32 or the sharded-store hang. Our work is complementary (rented-GPU recipe, store workaround, throughput bound), not a replacement.

## Repository layout

| Folder | Content |
| --- | --- |
| `recipe/` | Scripts run on the Colab VMs: `chain.sh` (dependencies, tool build, input download, import, window check, fit), `run_normals.sh` and `seeds_chain.sh` (fits with predicted normals), profiling wrappers |
| `logs/` | Run logs, metrics, timings and import reports of the L4 matrix, the L4 seeds and the T4 calibration |
| `profiles/` | Stack-sampling profile and torch profiler trace of the L4 fit |
| `analysis/` | Scripts that recompute the figures from `logs/` and `profiles/`; `analysis/output/` holds their captured outputs |
| `probe-3d/` | 3D throughput probe, its local tests and the result extracts of the three machines |
| `ink3d-jax/` | JAX/Flax port of the 3D ink model, PyTorch reference, parity test and its stored result |

## Reproduction

Recompute the figures from the shipped logs (Python 3.13, standard library only, from the repository root):

```
python analysis/recipe_timings.py
python analysis/analyze_l4_matrix.py
python analysis/analyze_seeds.py
python analysis/check_nonfinite_normals.py
python analysis/gpu_util.py
python analysis/analyze_profile.py
python analysis/trace_summary.py
python analysis/probe3d_ratios.py
python analysis/parity_summary.py
```

Run a fit on a Colab-like Ubuntu VM with root, one NVIDIA GPU and `/content` as working directory:

```
STEPS=10001 TAG=full_fp64_nonorm bash recipe/chain.sh
MAX_PRECISION_FLOAT=64 bash recipe/run_normals.sh
```

The first command runs the whole recipe and a fit without normals; the second adds the predicted normals (run it after the first, with `recipe/summarize_run.py` copied to `/content/work`). `MAP.md` gives the launch command of every run family. The recipe scripts were run on Colab VMs to produce the logs; they were not rerun from this repository layout.

## AI assistance

AI agents were used in this work, including Claude Fable 5.2 (Anthropic) and Gemini 4 Neon (Google).

## Licence

This repository is released under the MIT licence (see [`LICENSE`](LICENSE)). The `villa` repository is MIT-licensed; the 3D ink model is MIT-licensed. The input data are the public Vesuvius Challenge datasets and are not redistributed here.
