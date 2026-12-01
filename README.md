# Running and fixing the official spiral fitter on one rented L4 GPU: a measured recipe, an O(1) UUID shard-routing fix in `vc_object_store`, CUDA launch optimization, exact winding-graph repair, and a pure-JAX TPU 3D ink port

Vesuvius Challenge Progress Prize submission, November 2026. Antoine Olivier, independent researcher.

This repository holds the recipe scripts, the C++ `vc_object_store` patch and benchmark suite, the CUDA `_foreach` launch optimization, the certified exact winding-graph repair solver, the pure-JAX TPU 3D ink port and logs, and the analysis scripts that recompute the reported figures. [`MAP.md`](MAP.md) maps each number below to its command and input file, and says which statements cannot be reproduced from this repository.

## Abstract

We make the official `spiral-fitting` pipeline (Vesuvius Challenge `villa` repository, pinned at commit `0bddf27`) reproducible on one rented Colab L4 GPU, fix a root-cause sharding bottleneck in `vc_object_store` against `villa` `main` (`8e24544e`), and benchmark targeted solver and accelerator improvements. On PHerc. Paris 4 (first 100,000 of 931,104 fibers; z in [7000, 7200); 33,355 strips), setup before optimization takes about 29 minutes on an L4 versus 109 on a T4. We locate a stall on sharded native stores (`shards > 1`), give a single-shard workaround (import in 17 s), and ship a surgical C++ fix (`vc-store-shard-fix/fix.patch`, 6 files, +163/-8 lines, submitted upstream as [ScrollPrize/villa#2828](https://github.com/ScrollPrize/villa/pull/2828)) that routes `resolveObjectVersion` via `readPlan` UUID hashing: SQLite version probes drop from 17.51 to 1.00 per hit (33.0 to 1.0 per miss) on 32 shards, matching 1-shard total SQL counts (450,000 vs 2,100,788 before on 50k objects) and accelerating 32-shard `objectsAtVersions` by 2.97x (10k) and 2.87x (50k), with 52/53 runnable CTest C++ tests passing (including a new `sqlite3_trace_v2` regression test). Public predicted normals raise satisfied fibers from 9.6% to 14.8% (+54.6% relative) in FP64, at 27% lower throughput; FP32 gives no throughput gain at 200 slices (19.84 vs 19.80 it/s, 3 seeds). Acting on the host launch bottleneck (~1,465 kernels/step, GPU busy ~28%), vectorizing `_sanitize_nonfinite_grads_` with PyTorch `_foreach` cuts launches from 305 to 32 (-89.5%) with bit-exact `uint32` parity and a 3.77x speedup on RTX 3070 (6.38x with NaN/Inf). For `find_inconsistent_windings.py::solve_min_edge_fix`, our drop-in `scipy`/HiGHS solver solves 18/18 synthetic graphs (vs 4/18 for `villa`'s big-M) and proves optimality (`obj = 13`) in 2.31 s on the real PHerc. Paris 4 graph (12,839 nodes, 26,943 edges) where `villa` times out (>15 s), backed by an independent `fractions.Fraction` verifier and a 7-node minimum-cut counterexample. Finally, we add a 3D throughput probe (TPU v6e1 is 6.03x L4 on 3D ViT, 1.38x on 3D Conv) and execute our pure-JAX (zero-Flax) port of `ink_paris4_3d_4.8um_gambiarra` (max logit deviation 1.11e-4) on Google TPU v5e1 on real PHerc. 1667 data (295.42 tiles/s / 38.72 Mvox/s in bf16 vs 87.89 in f32, 3.36x; overfit gate F1 = 1.000; honest negative cross-scroll transfer result at pooled 32x64x64 FOV).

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
2. **Sharding hang, workaround, and root-cause C++ fix (`vc-store-shard-fix/`).** A sharded native store stalls in `store.selected_inputs` (`object_store_inputs.py:839`) down to `StoreReader.cpp:25` (`objectsAtVersions`) -> `detail::resolveObjectVersion` (`History.cpp:776`): with `shards: 32` for >20 minutes (run stopped), with `shards: 16` still blocked after 6 minutes (5,000-fiber test). A single-shard store (`shards: 1`) imports 100,000 fibers in 17 s on L4 (32 s on T4) and unblocks every fit. **Root cause & upstream fix**: `resolveObjectVersion` called `resolveReference` (`ObjectCollection.cpp:284-290`), scanning all `S` shards linearly instead of routing by UUID hash per `vc_object_store/docs/collections.md:89`. Our surgical C++ patch against `villa` `main` (`8e24544e`, `6 files, +163/-8`, `vc-store-shard-fix/fix.patch`, upstream PR [ScrollPrize/villa#2828](https://github.com/ScrollPrize/villa/pull/2828)) adds `StatementPool::objectReferenceSource` routed via compiled `readPlan` UUID hashing (without altering `referenceSource` for revisions/artifacts). Measured over 5 iterations in Release (`vc-store-shard-fix/results_summary.json`): on 32 shards, SQLite version probes drop from **17.58 -> 1.00/hit** and **33.0 -> 1.0/miss** (10k: **794.16 -> 267.74 ms, 2.97x**; 50k: **3,868.85 -> 1,347.51 ms, 2.87x**), matching 1-shard total SQL counts (`450,000` vs `2,100,788` before on 50k) with zero 1-shard regression (`1.02-1.05x`). CTest (`vc-store-shard-fix/ctest_after.log`): **52/53 runnable C++ tests pass** including the new `routedObjectVersionLookup` `sqlite3_trace_v2` regression test and `object_store_coherent_api` (`18.56 s` solo); `object_store_ssh` is skipped and `object_store_durable_drafts:216` fails only because Colab runs as `root` (where `chmod` read-only directories stay writable).
3. **Predicted normals.** Satisfied fibers 3,197 -> 4,941 of 33,355 (9.6% -> 14.8%, +54.6% relative) and satisfied points 32.4% -> 38.1% in FP64; `dense_normals` loss 25.27 -> 5.91 over the run with normals (first to last logged value); throughput 27.40 -> 19.90 it/s (-27%). The no-normals baseline is a single seed; the seed-to-seed standard deviation (0.2-0.4 point, measured with normals) is far smaller than the 5.2-point gap.
4. **FP32 versus FP64** (with normals, 3 seeds, mean +/- standard deviation): satisfied fibers 14.99 +/- 0.37% vs 15.01 +/- 0.22%; satisfied points 37.89 +/- 0.18% vs 38.06 +/- 0.32%; steady throughput 19.84 +/- 0.22 vs 19.80 +/- 0.13 it/s. `umbilicus_loss` is higher with FP32 in 3 of 3 seeds (0.0157 +/- 0.0081 vs 0.0066 +/- 0.0018; all values < 0.025). Verdict: no throughput gain at 200 slices, so we do not propose an FP32 pull request (the switch already exists upstream, `devices.py:66`). Zero non-finite gradient steps in 8 of 8 runs.
5. **Bottleneck and `_foreach` CUDA launch optimization (`spiral-launch-opt/`).** Stack sampling: main thread 58% of one core, whole process 0.97 core; GPU utilization averages 28-30% (medians 31-35%). Kernel profile (steps 305-307): ~1,465 kernels/step, median 1.3 us, GPU busy 10-11 ms of 61-64 ms profiled (~28% unprofiled), blocking syncs 0.2 ms. Acting on `_sanitize_nonfinite_grads_` (78 launches/step in our trace), replacing the per-parameter loop with `torch._foreach_norm(..., ord=inf)` + `torch._foreach_add_` (`spiral-launch-opt/sanitize_foreach.patch`) cuts CUDA launches from **305 to 32 (-89.5%, zero host sync)** on 20 parameter tensors (7.29 M elements, RTX 3070), accelerating median latency **3.77x** on clean steps (`1.6568 -> 0.4389 ms`) and **6.38x** on NaN/Inf steps (`3.2311 -> 0.5068 ms`) with verified bit-for-bit `uint32` parity (`spiral-launch-opt/results_rtx3070.json`).
6. **3D throughput probe** (volume 128^3, batch 2, bf16): TPU v6e1 is 6.03x an L4 on a 3D ViT (85.84 M parameters, remat on all machines) and 1.38x on a 3D Conv net (25.19 M, no remat on v6e1 and L4). TPU v5e1 is 2.26x and 0.75x (v5e1 Conv required remat). Cost per step from observed Colab rates (v6e1 6.09 CU/h; L4 2.33 or 1.94 CU/h): ~0.43x (or 0.52x) L4 on ViT, ~1.9x (or 2.3x) on Conv.
7. **3D ink model in pure JAX on Google TPU v5e1 (`ink3d-jax/`).** `ink_paris4_3d_4.8um_gambiarra` (MIT, 24,500,769 parameters, SHA-256 verified) ported to Flax and to dependency-free pure JAX (`model_pj.py`, max logit deviation 1.11e-4 / 1.60e-4 vs our PyTorch transcription; negative control 0.27). Executed on Google TPU v5e1 (`JAX 0.11.2`, `ink3d-jax/results/tpu_v5e1_1667.json`) on 384 real `PHerc. 1667` zarr chunks (`w031` train/val with strict 1-chunk exclusion margin + `w028` cross-segment test): inference reaches **295.42 tiles/s (`38.72 Mvox/s`) in `bf16` MXU vs 87.89 tiles/s (`11.52 Mvox/s`) in `f32` (3.36x)**; overfit sanity gate hits **F1 = 1.000, SoftDice = 0.9999** in `36.42 s` (steady training up to `14.67 steps/s`). Controlled 250-step transfer from Paris 4 weights on 192 pooled `32x64x64` `w031` tiles stays below the all-ink floor (`w031` AP `0.220`, `w028` AP `0.356` vs scratch `0.255`/`0.309` and permuted-label negative control `0.224`/`0.317`), documenting a negative cross-scroll transfer result at small 2x-pooled `128x128` FOV.
8. **Exact certified winding-graph repair (`winding-solver/`).** Targeting `spiral-fitting/find_inconsistent_windings.py::solve_min_edge_fix`, our drop-in `scipy`/HiGHS solver (non-editable contraction, Tarjan biconnected decomposition, series reduction, TU L1 warm-start, per-BCC tight `M_B`, edge-disjoint cycle packing and lazy cycle cuts) proves optimality on **18/18** synthetic cylindrical benchmarks (`1k-5k` edges, `0.013-4.48 s`) vs **4/18** for `villa`'s big-M MILP (`4/4` exact parity), and on the **real PHerc. Paris 4 graph** (`12,839` nodes, `26,943` edges) proves **`obj = 13` in `2.31 s`** (`5,178` bridges pruned, `5/91` inconsistent BCCs, `M_B <= 9`) where `villa`'s big-M (`M = 22,898`) times out (`>15 s`). Backed by an independent stdlib `fractions.Fraction` verifier (100% PASS, 0 redundant cuts) and a verified 7-node, 14-edge counterexample showing why pure minimum-cut fails on correlated fiber jumps (`recall 0.0` vs `1.0` group-sparse; `winding-solver/results_winding.json`).

## Limits and reservations

- **Scope.** Fibers only (100,000 of 931,104), one 200-slice window, one scroll, no patches; not a full-scroll fit.
- **Seeds.** n = 3 per precision; the no-normals baseline has one seed. One window only.
- **Precision gain.** Zero at 200 slices on an L4; a larger window or another GPU may differ.
- **Loss values.** The final total loss is not comparable across seeds (it is dominated by sharp spikes of `unattached_pcl_radius_loss`, seed-dependent, not precision-dependent); we report satisfaction and the normals loss instead.
- **Host-bound claim.** Measured on three profiled steps, one seed, FP64, no normals; "a larger GPU would not help" is an estimate.
- **Ink port.** Parity is against our own PyTorch transcription of the villa sources, not against the villa `NetworkFromConfig` class itself.
- **Cost probe.** The cost ratios in point 6 are derived from usage rates observed on single runs, not from a controlled billing test. The v5e1 Conv result uses remat, the L4 and v6e1 ones do not; v6e1 float32 and A100 were not measured.
- **Upstream & integration limits.** The `vc_object_store` C++ fix is verified with CTest and before/after microbenchmarks against `villa` `8e24544e` and submitted as [ScrollPrize/villa#2828](https://github.com/ScrollPrize/villa/pull/2828) (open, not yet merged; `incidentEdges` left unchanged for minimal scope; not re-timed inside a full 100k-fiber Colab fit). The `_foreach` `_sanitize_nonfinite_grads_` speedup is benchmarked standalone on RTX 3070 (not yet re-timed inside a 10,001-step L4 fit). The winding-graph repair solver is benchmarked standalone on synthetic + real PHerc. Paris 4 graphs (not yet wired into a full fit). The TPU v5e1 run evaluates 192 pooled `32x64x64` tiles on two PHerc. 1667 segments and reports an honest negative transfer result at that FOV.
- **Not reproducible from this repository.** Source-line references into `villa`, the Colab allocation and usage rates, the T4 vCPU count, the 931,104 total, the store of the `shards: 16` test and the parameter count of the ink weights are statements or inputs, not recomputed here. The JAX parity test was not rerun for this repository (the stored result is re-read). `MAP.md` lists each case.
- **Prior work.** A July 2026 submission, `spiral-fit-consumer-gpu`, replaces the sparse GPU cache and the point-to-patch link step to run the fitter on a 12 GB consumer GPU; its README does not address FP32 or the sharded-store hang. Our work is complementary (rented-GPU recipe, store workaround, throughput bound), not a replacement.

## Repository layout

| Folder | Content |
| --- | --- |
| `recipe/` | Scripts run on the Colab VMs: `chain.sh` (dependencies, tool build, input download, import, window check, fit), `run_normals.sh` and `seeds_chain.sh` (fits with predicted normals), profiling wrappers |
| `vc-store-shard-fix/` | Root-cause C++ patch (`fix.patch`), idempotent patcher (`apply_fix.py`), C++ microbenchmark (`bench_sharded_versions.cpp`), Colab runner (`run_cpp_bench.sh`), CTest log and before/after JSON (`results_summary.json`) |
| `spiral-launch-opt/` | Bit-exact `_foreach` patch for `_sanitize_nonfinite_grads_` (`sanitize_foreach.patch`), RTX 3070 CUDA benchmark (`bench_launch_rtx3070.py`) and results (`results_rtx3070.json`) |
| `winding-solver/` | Certified exact `scipy`/HiGHS winding-graph repair solver, stdlib `fractions.Fraction` verifier, 7-node min-cut counterexample, synthetic + real PHerc. Paris 4 benchmark (`bench_winding_repair.py`, `results_winding.json`) |
| `logs/` | Run logs, metrics, timings and import reports of the L4 matrix, the L4 seeds and the T4 calibration |
| `profiles/` | Stack-sampling profile and torch profiler trace of the L4 fit |
| `analysis/` | Scripts that recompute the figures from `logs/` and `profiles/`; `analysis/output/` holds their captured outputs |
| `probe-3d/` | 3D throughput probe, its local tests and the result extracts of the three machines |
| `ink3d-jax/` | Flax and pure-JAX (`model_pj.py`) ports of the 3D ink model, PyTorch reference, parity test, TPU v5e1 training/eval script (`tpu_ink_sprint.py`), and measured TPU v5e1 PHerc. 1667 results (`results/tpu_v5e1_1667.json`) |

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
