# MAP: numbers of the submission text -> command and input file

All commands are run from the repository root with Python 3.13 (standard library only for `analysis/`). Each command
below was run once; its captured output is in `analysis/output/<script>.txt`. "Text" is the submission text
(`README.md`, results 1 to 7). A number is either recomputed here, or marked **not reproducible from this
repository** with the reason.

## Layout

| Folder | Content |
| --- | --- |
| `recipe/` | Shell and Python scripts run on the Colab VMs: `chain.sh` (stages 1-6), `run_normals.sh`, `seeds_chain.sh`, `summarize_run.py`, `profiled_fit.py`, `torchprof_fit.py`, `mesure-import.sh` |
| `analysis/` | Scripts that recompute the numbers from `logs/` and `profiles/`; `analysis/output/` holds their captured outputs |
| `logs/chain-L4/` | L4 matrix, seed 1: 4 runs of 10,001 steps (`runs/full_fp{64,32}_{nonorm,norm}`), `timings.csv`, import `store-100k/report.json` |
| `logs/chain-T4/` | T4 calibration: `cal200` and `cal200_5k` (sharded store, stopped), `cal200_s1` (single shard), `timings.csv`, both import reports |
| `logs/seeds-L4/` | L4 seeds 2 and 3 with normals (`runs/s{2,3}_fp{64,32}_norm`, with `cpu.log`), `timings.csv` |
| `logs/inputs-small/umbilicus.json` | Paris 4 umbilicus control points |
| `profiles/stack-sampling-L4/` | Main-thread stack sampling run (`runs/prof_fp64_nonorm/profile.json`) |
| `profiles/torchprof-L4/` | torch profiler trace (`profile.out.gz`), `trace_summary.txt`, `run.log`, `time.txt` |
| `probe-3d/` | 3D throughput probe (`sonde_tpu_3d.py`), its local tests, and `results/*.log` (clean extracts of the DEVICES/CONFIG/RESULT/WATCHDOG lines of the three machines) |
| `ink3d-jax/` | JAX/Flax port (`model_jax.py`), PyTorch reference (`ref_torch.py`), parity test (`parity.py`), stored result `results/parity-64.json` |

## How each run family was launched

All runs: Colab VM, one NVIDIA GPU, `/content/work`, `villa` at `0bddf27`, z window [7000, 7200), 100,000 fibers,
`WANDB_MODE=disabled`. Environment variables are documented in the header of each script.

| Run family | Command (on the VM) | Output kept in |
| --- | --- | --- |
| Recipe stages 1-5 + no-normals fits | `STEPS=10001 TAG=full_fp64_nonorm bash recipe/chain.sh`, then `STEPS=10001 TAG=full_fp32_nonorm MAX_PRECISION_FLOAT=32 bash recipe/chain.sh` | `logs/chain-L4/` |
| Fits with normals, seed 1 | `MAX_PRECISION_FLOAT=64 bash recipe/run_normals.sh` and `MAX_PRECISION_FLOAT=32 bash recipe/run_normals.sh` (after stages 1-5, `recipe/summarize_run.py` copied to `/content/work`) | `logs/chain-L4/runs/full_fp{64,32}_norm` |
| Fits with normals, seeds 2 and 3 | `DEADLINE_EPOCH=<epoch seconds> bash recipe/seeds_chain.sh` (default `RUNS_SPEC="2:64 2:32 3:64 3:32"`) | `logs/seeds-L4/` |
| T4 calibration | `chain.sh` with `TAG=cal200` (200 steps) on the sharded store, `TAG=cal200_5k`, then a single-shard re-import (`import_100k_s1`) and `TAG=cal200_s1` | `logs/chain-T4/` |
| Stack sampling | `STEPS=4001 TAG=prof_fp64_nonorm FIT_SCRIPT=/content/work/profiled_fit.py bash recipe/chain.sh` (`PROF_START_LINES=4`, `PROF_END_LINES=16` defaults) | `profiles/stack-sampling-L4/` |
| torch profiler | `fit_spiral.py` through `recipe/torchprof_fit.py` (steps 305-307), 501-step run tagged `tprof_fp64_nonorm` (inferred from `profiles/torchprof-L4/run.log`; the exact launch line was not kept) | `profiles/torchprof-L4/` |

Two scripts are reconstructions rather than copies, because the originals were shell text embedded in other
driver files that are not shipped: `recipe/run_normals.sh` (merges the two embedded copies, which differed only by
precision and run tag) and `recipe/summarize_run.py` (identical to the heredoc of stage 6 of `chain.sh`, written to a file
because `SKIP_FIT=1` exits before that stage). `analysis/trace_summary.py` was originally run on the VM; it now takes a path.

## Result 1: recipe time (L4 1,757 s, T4 6,523 s)

Command: `python analysis/recipe_timings.py`. Input: `logs/chain-L4/timings.csv`, `logs/chain-T4/timings.csv`.

| Number in the text | Recomputed | Status |
| --- | --- | --- |
| L4: 1,757 s (29 min), includes the 144 s normals download | deps 278 + villa_sync 839 + build 136 + rclone_inputs 339 + import 17 + verify_window 4 = 1,613 s; plus rclone_normals 144 s = **1,757 s (29.3 min)** | exact |
| T4: 6,523 s (109 min), no normals download | deps 248 + villa_sync 4,448 + build 1,625 + rclone_inputs 171 + import 27 + verify_window 4 = **6,523 s (108.7 min)** | exact |
| 144 s download of the normals | `rclone_normals,144` in `logs/chain-L4/timings.csv` | exact |
| 12 vs 2 vCPU | L4: `JOBS=12` appears in `profiles/stack-sampling-L4/chain.log`; the T4 vCPU count is **not in the logs** | **not reproducible**: the T4 vCPU count, and the cause of the difference, which the text itself marks as inferred |

## Result 2: sharding hang and workaround

Command: `python analysis/recipe_timings.py` (second and third blocks). Inputs: `logs/chain-T4/store-100k/report.json`
(32 shards), `logs/chain-T4/store-100k-s1/report.json` and `logs/chain-L4/store-100k/report.json` (1 shard),
`logs/chain-T4/runs/{cal200,cal200_5k,cal200_s1}/summary.json`.

| Number in the text | Recomputed | Status |
| --- | --- | --- |
| Single shard imports 100,000 fibers in 17 s on the L4 | `import_100k_s1,17` in `logs/chain-L4/timings.csv`; `report.json` end-to-end 16.1 s, `shards: 1`, `fibers: 100000` | exact |
| 32 s on the T4 | `import_100k_s1,32` in `logs/chain-T4/timings.csv`; `report.json` end-to-end 32.6 s | exact |
| `shards: 32`: fit blocked more than 20 minutes (run stopped) | `cal200`: `stop_reason=no_step_20min`, `fit_duration_s=1205`, `metrics_lines=0`; the store report has 32 shards (`per_shard` has 32 entries) | exact |
| `shards: 16`: still blocked when stopped after 6 minutes (5,000-fiber test) | `cal200_5k`: `stop_reason=no_step_6min`, `fit_duration_s=362`, `metrics_lines=0`. The store used for this run is **not in `logs/`** (no report), so its `shards: 16` value is **not reproducible from this repository** | partial: stop reason and duration only |
| Single shard unblocks the fit | `cal200_s1`: `fit_code=0`, `completed`, 1 metrics line (200 steps, 1,163 s; JIT warm-up included) | exact |
| Blocked in `store.selected_inputs` (`object_store_inputs.py:839`) down to `StoreReader.cpp:25` (`objectsAtVersions`) | The T4 `run.log` files do not contain the stack | **not reproducible**: these file/line references come from inspection of the `villa` sources and of a live process; no stack dump is shipped |
| "3 of 3 requests refused for each" (H100, A100) | Not in the logs | **not reproducible** (a statement about the Colab allocation, not a measurement) |
| "We have not filed an upstream issue" | Statement of fact about the authors, not in the data | **not reproducible** |

## Result 3: predicted normals

Commands: `python analysis/analyze_l4_matrix.py`, `python analysis/check_nonfinite_normals.py`,
`python analysis/analyze_seeds.py`. Inputs: `logs/chain-L4/runs/full_fp64_{nonorm,norm}/{summary.json,run.log,metrics.jsonl}`.

| Number in the text | Recomputed | Status |
| --- | --- | --- |
| Satisfied fibers 3,197 -> 4,941 of 33,355 (9.6% -> 14.8%) | `pcls=3197/33355 (9.6%)` and `pcls=4941/33355 (14.8%)` | exact |
| +54.6% relative | 4,941 / 3,197 = 1.5455 | exact |
| Satisfied points 32.4% -> 38.1% | `53950/166543 (32.4%)` and `63408/166543 (38.1%)` | exact |
| `dense_normals` loss 25.27 -> 5.91 | `check_nonfinite_normals.py`: iteration 0 = 25.27, iteration 10,000 = 5.91 (FP64 with normals). The no-normals runs do not log this term | exact (first and last logged value of the same run) |
| Throughput 27.40 -> 19.90 it/s (-27%) | `steady_it_s` 27.4 and 19.9; 19.9 / 27.4 = 0.726 | exact |
| 33,355 strips; 166,543 strip points; 37,895 fibers cross the window | `run.log` of the fits and `verify_window.out` (`n_crossing_window: 37895`) | exact |
| "of 931,104 fibers" (full source count) | **Not in the logs** (the reports only give the 100,000 imported) | **not reproducible** |
| Seed-to-seed standard deviation 0.2-0.4 point; gap 5.2 points | `analyze_seeds.py`: 0.22 and 0.37 (fibers), 0.32 and 0.18 (points); 14.8 - 9.6 = 5.2 | exact |
| The no-normals baseline is a single seed | `logs/chain-L4` holds one no-normals run per precision | exact |

## Result 4: FP32 versus FP64 (with normals, 3 seeds)

Commands: `python analysis/analyze_seeds.py` (also writes `analysis/output/tableau-seeds.md`),
`python analysis/check_nonfinite_normals.py`. Inputs: the six `*_norm` runs of `logs/chain-L4` and `logs/seeds-L4`
(`summary.json`, `run.log`, `metrics.jsonl`).

| Number in the text | Recomputed | Status |
| --- | --- | --- |
| Satisfied fibers 14.99 +/- 0.37% (FP32) vs 15.01 +/- 0.22% (FP64) | 14.99 ± 0.37 and 15.01 ± 0.22 | exact |
| Satisfied points 37.89 +/- 0.18% vs 38.06 +/- 0.32% | 37.89 ± 0.18 and 38.06 ± 0.32 | exact |
| Steady throughput 19.84 +/- 0.22 vs 19.80 +/- 0.13 it/s | 19.84 ± 0.22 and 19.80 ± 0.13 | exact |
| `umbilicus_loss` 0.0157 +/- 0.0081 (FP32) vs 0.0066 +/- 0.0018 (FP64), higher in 3 of 3 seeds, all < 0.025 | 0.0157 ± 0.0081 and 0.0066 ± 0.0018; paired differences +0.0170, +0.0017, +0.0089; maximum value 0.0247 (seed 1, FP32) | exact (the 0.025 bound holds by 0.0003) |
| Zero non-finite gradient steps in 8 of 8 runs | `check_nonfinite_normals.py`: 8 of 8, over every logged line | exact |
| Total loss not comparable across seeds, dominated by spikes of `unattached_pcl_radius_loss` | `python analysis/analyze_loss_smooth.py` (mean of the last 10 points: 18-44; radius term 8-34; loss without radius term 9.5-9.9) and `python analysis/analyze_radius_term.py` (trajectories) | supports the statement |
| "No FP32 pull request"; "the switch already exists upstream, `devices.py:66`" | Reference to the upstream source | **not reproducible** (upstream file not shipped); the `FIT_SPIRAL_MAX_PRECISION_FLOAT` switch itself is used in `recipe/chain.sh` |

Note on run durations: `s2_fp64_norm` took 1,654 s wall (the others 796-806 s) because it also ran the cold JIT;
the steady throughput (iteration >= 2000) is unaffected.

## Result 5: bottleneck

Commands: `python analysis/gpu_util.py`, `python analysis/analyze_profile.py`, `python analysis/trace_summary.py`,
`python -I analysis/launch_attrib.py`, `python analysis/analyze_cpu_and_loss.py`. Inputs: `logs/chain-L4/runs/*/vram.csv`,
`profiles/stack-sampling-L4/runs/prof_fp64_nonorm/profile.json`, `profiles/torchprof-L4/profile.out.gz`.

| Number in the text | Recomputed | Status |
| --- | --- | --- |
| Main thread uses 58% of one core | `analyze_profile.py`: 58 % | exact |
| Whole process 0.97 core | 0.97 core(s) | exact |
| GPU utilization averages 28-30% over the three runs with a clean fit window (medians 31-35%) | `gpu_util.py`: mean 28.0 / 27.6 / 30.4% and median 31 / 31 / 35% for the three runs with a clean fit window (`full_fp32_norm`, `full_fp64_norm`, `full_fp32_nonorm`); the 4th run (`full_fp64_nonorm`) shows mean 9.4%, median 0%: 176 of its 242 retained samples read 0% (its wall time is 1,500 s for 987 s of optimisation, the rest being the cold JIT warm-up and the end of the run, with memory above the 300 MiB threshold and an idle GPU) | exact for the three clean runs (27.6 rounds to 28); the 4th run is excluded for the reason given |
| About 1,465 kernels per step | `trace_summary.py`: 1,467 / 1,465 / 1,465 (steps 305, 306, 307) | exact |
| Median kernel 1.3 us | 1.344 / 1.344 / 1.345 us | exact |
| GPU busy 10-11 ms of 61-64 ms per step (profiler on) | 11.06 / 10.30 / 10.45 ms of 63.77 / 61.33 / 60.79 ms | exact (60.8 ms for the third step, text says 61) |
| About 10.5 ms of 36.8 ms, 28%, without the profiler | 36.8 ms = 1 / 27.2 it/s (stack-sampling window throughput); 10.5 / 36.8 = 28.5%. This is a derived estimate (the profiler-on busy time divided by the profiler-off step time); no run measured it directly | derived, as the text says |
| Blocking synchronizations 0.2 ms | `cuda_sync_api_ms` 0.21 / 0.21 / 0.21 | exact |
| Launch API time (not in the text) | `cuda_launch_api_ms` about 10.4-10.7 ms per step, close to the GPU busy time | supporting |
| Host-launch-bound; "a faster GPU would not help"; levers (fusion, `torch.compile`, CUDA graphs) | Interpretation | **not reproducible**: estimate, never tested on an H100 or A100 (stated in the text) |
| H100/A100 never assigned | Not in the logs | **not reproducible** |

`analysis/analyze_cpu_and_loss.py` (per-thread CPU during the seeds runs) is supporting material: main thread mean 75-87%
of a core, machine idle about 89%.

## Result 6: 3D throughput probe

Command: `python analysis/probe3d_ratios.py`. Inputs: `probe-3d/results/{tpu-v6e1,gpu-l4,tpu-v5e1}.log`.

| Number in the text | Recomputed | Status |
| --- | --- | --- |
| v6e1 = 6.03x an L4 on the 3D ViT (net B, 85.84 M parameters) | 5.70387 / 0.94559 = 6.03; `param_count=85843712`; `remat_used=True` on all three machines | exact |
| v6e1 = 1.38x on the 3D Conv (net A, 25.19 M) | 2.11658 / 1.53392 = 1.38; `param_count=25188225`; no remat on v6e1 and L4 | exact |
| v5e1 = 2.26x on the ViT | 2.13235 / 0.94559 = 2.2552, which rounds to 2.26 | exact |
| v5e1 = 0.75x on the Conv; the v5e1 Conv run needed remat | 1.15306 / 1.53392 = 0.752; `remat_used=True` on v5e1 (the first attempt without remat ran out of memory, recorded in `attempts`) | exact |
| Cost per step: about 0.43x (or 0.52x) the L4 cost on the ViT | (6.09 / 2.33) / 6.03 = 0.43 and (6.09 / 1.94) / 6.03 = 0.52 | exact **given the rates** |
| About 1.9x (or 2.3x) on the Conv net | 1.89 and 2.28 | exact given the rates (2.28 rounds to 2.3) |
| Usage rates: v6e1 6.09; L4 2.33 (weekend runs) or 1.94 (earlier pilot) compute units per hour | **Not in this repository**; they are inputs read from the Colab interface | **not reproducible** (inputs of the cost ratios) |
| v6e1 float32 and A100 not measured | `probe-3d/results/tpu-v6e1.log` holds only the two bf16 128^3 configurations (A128, B128); `gpu-l4.log` and `tpu-v5e1.log` also hold float32 ones; no A100 log | consistent with the text |

The extracts in `probe-3d/results/` keep the original `CONFIG`/`RESULT` lines verbatim; a few strings emitted by the
probe in its original (French) wording appear inside those JSON lines (for example error messages). They were not
edited so that the logs stay byte-faithful. The script itself has been translated; messages it prints now differ
from the strings inside these logs.

## Result 7: 3D ink model in JAX/Flax

Command: `python analysis/parity_summary.py`. Input: `ink3d-jax/results/parity-64.json` (and `parity-64.log`).

| Number in the text | Recomputed | Status |
| --- | --- | --- |
| Max absolute logit deviation 1.11e-4 over 5 random 64^3 inputs | `max_abs_over_inputs` = 1.106e-04 (rows: 1.106e-4, 8.20e-5, 8.20e-5, 7.06e-5, 6.48e-5) | exact (stored result re-read; recomputed max of the rows) |
| Negative control 0.27 | `negative_control_head_x1.01_max_abs` = 0.2716 | exact |
| Criterion | 1e-3, `pass: true` | exact |
| Re-running the parity | `python -I -X utf8 ink3d-jax/parity.py <model.safetensors> 64 5 20261127` needs jax 0.12.1, flax, torch 2.15 (CPU) and the weights | **not reproducible from this repository**: jax and flax were not installed in the checking environment (torch was, but the comparison needs both), and the weights are not shipped |
| 24,500,769 parameters | Not in the stored result | **not reproducible** (a property of the weights file) |
| `ink_paris4_3d_4.8um_gambiarra` is MIT-licensed | Licence of the upstream model | **not reproducible** (no licence file shipped) |
| Reference is "our PyTorch transcription of the villa sources" | `ink3d-jax/ref_torch.py` (header explains the gap to the villa `NetworkFromConfig` class) | the limitation is stated in the text |

## Statements of the text outside results 1-7 that are not reproducible here

- "Prior work" paragraph (July 2026 submission `spiral-fit-consumer-gpu`): external reading, not data.
- Hardware line (12 vCPU, 24 GB VRAM for the L4): the 12 vCPU is visible as `JOBS=12` in `profiles/stack-sampling-L4/chain.log`; 24 GB comes from the L4 specification (the logs show a peak VRAM use of about 1 GiB).
- "z_fit = z_AFV / 4": consistent with `store_opened_ro` / `z_fit_max_overall` in `verify_window.out`, but an interpretation of the import tool.
- Public dataset URLs: in `recipe/chain.sh` and `recipe/run_normals.sh` (no download is run by the analysis scripts).

## Changes made to the original files

- Comments, docstrings and messages of the kept scripts were translated to English; no code was changed except
  paths (analysis scripts take the repository root from their own location and an optional argument) and the
  removal of the personal object-store author label, now the environment variable `OBJECT_STORE_AUTHOR`
  (default `fit-recipe`).
- The object-store author label recorded in the ten `time.txt` files (`--object-store-author <label>`) was
  replaced by `fit-recipe`. The `summary.json` files store a SHA-256 for each log file; those hashes of `time.txt` therefore no longer match.
- Raw logs are otherwise untouched, including a few French strings printed by the original scripts, and the
  mangled "?" that replaces the em dash in `profiles/torchprof-L4/run.log` progress lines (a terminal encoding
  artefact of that capture; `analysis/` regexes expect the em dash and are applied only to the L4 matrix and seeds logs).
- Not shipped: remote launch/pull/poll helpers, PowerShell scripts, the wide-store variants, internal working notes,
  `pull.txt` captures, `__pycache__`. No file in the repository exceeds 1 MB.
- `profiles/torchprof-L4/launch_attrib.txt` (French-language output of the original run) was replaced by the recomputed
  `analysis/output/launch_attrib.txt`; `profiles/torchprof-L4/trace_summary.txt` is the original output, unchanged (it
  prints the VM path `/content/work/runs/tprof_fp64_nonorm/profile.out`).

## Added 2026-12-01 sprint evidence (Results 2, 5, 7, 8)

| Folder / File | Evidence mapped |
| --- | --- |
| `vc-store-shard-fix/fix.patch`, `results_summary.json`, `ctest_after.log` | Root-cause C++ UUID-routed `objectReferenceSource` fix against `villa` `8e24544e` (`6 files, +163/-8`): 32-shard `objectsAtVersions` `17.58 -> 1.00` probes/hit, `33.0 -> 1.0` probes/miss, `794.16 -> 267.74 ms` (`2.97x`, 10k) and `3,868.85 -> 1,347.51 ms` (`2.87x`, 50k), `450,000` SQL matching 1-shard, `52/53` runnable CTest tests passing (`object_store_collection` + `object_store_coherent_api` pass; `object_store_durable_drafts:216` root-container chmod only). |
| `spiral-launch-opt/sanitize_foreach.patch`, `bench_launch_rtx3070.py`, `results_rtx3070.json` | `_sanitize_nonfinite_grads_` `_foreach` CUDA vectorization on RTX 3070 (`20` tensors, `7.29 M` elements): `305 -> 32` CUDA launches (`-89.5%`), `1.6568 -> 0.4389 ms` (`3.77x` clean) and `3.2311 -> 0.5068 ms` (`6.38x` NaN/Inf), bit-exact `uint32` parity. |
| `winding-solver/bench_winding_repair.py`, `results_winding.json`, `README.md` | Drop-in `scipy`/HiGHS exact winding-graph solver + stdlib `fractions.Fraction` verifier: `18/18` synthetic optimal vs `4/18` `villa` (`4/4` parity), real PHerc. Paris 4 graph (`12,839` nodes, `26,943` edges) optimal `obj = 13` in `2.31 s` vs `villa` timeout (`>15 s`, `M = 22,898`), 7-node/14-edge min-cut counterexample (`recall 0.0` vs `1.0` group-sparse). |
| `ink3d-jax/model_pj.py`, `tpu_ink_sprint.py`, `results/tpu_v5e1_1667.json`, `results/tpu_v5e1_run.log` | Pure-JAX (zero-Flax) `ink_paris4_3d_4.8um_gambiarra` on Google TPU v5e1 (`JAX 0.11.2`) on 384 real PHerc. 1667 chunks (`w031`, `w028`): `295.42 tiles/s` (`38.72 Mvox/s`) bf16 vs `87.89` (`11.52 Mvox/s`) f32 (`3.36x`), overfit gate `F1 = 1.000` (`36.42 s`), honest negative cross-scroll transfer at `32x64x64` (`w031` AP `0.220`, `w028` AP `0.356` vs scratch `0.255`/`0.309` and permuted negative `0.224`/`0.317`). |
