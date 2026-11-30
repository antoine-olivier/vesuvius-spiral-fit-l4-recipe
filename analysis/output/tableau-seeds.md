# Step 8: FP64 against FP32 with normals, seeds 1, 2, 3 (L4, 10,001 steps, z=[7000,7200))

| Seed | Precision | End | Duration | steady it/s | Total loss | umbilicus_loss | PCLs satisfied | Points satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FP32 | rc=0 (completed) | 800 s | 20.05 | 105.07 | 0.0247 | 14.95 % | 37.83 % |
| 1 | FP64 | rc=0 (completed) | 800 s | 19.90 | 100.97 | 0.0078 | 14.81 % | 38.07 % |
| 2 | FP32 | rc=0 (completed) | 806 s | 19.61 | 18.97 | 0.0090 | 14.63 % | 37.75 % |
| 2 | FP64 | rc=0 (completed) | 1654 s | 19.65 | 19.01 | 0.0074 | 15.24 % | 38.38 % |
| 3 | FP32 | rc=0 (completed) | 796 s | 19.85 | 16.15 | 0.0134 | 15.38 % | 38.09 % |
| 3 | FP64 | rc=0 (completed) | 796 s | 19.85 | 21.28 | 0.0045 | 14.96 % | 37.74 % |

| Quantity | FP64 (mean ± standard deviation, n) | FP32 (mean ± standard deviation, n) | Paired FP32 − FP64 difference per seed |
| --- | --- | --- | --- |
| PCLs satisfied (%) | 15.01 ± 0.22 (n=3) | 14.99 ± 0.37 (n=3) | 0.13, -0.61, 0.42 |
| Points satisfied (%) | 38.06 ± 0.32 (n=3) | 37.89 ± 0.18 (n=3) | -0.25, -0.63, 0.34 |
| Total loss | 47.09 ± 46.68 (n=3) | 46.73 ± 50.54 (n=3) | 4.10, -0.05, -5.12 |
| umbilicus_loss | 0.0066 ± 0.0018 (n=3) | 0.0157 ± 0.0081 (n=3) | 0.0170, 0.0017, 0.0089 |
| Steady throughput (it/s) | 19.80 ± 0.13 (n=3) | 19.84 ± 0.22 (n=3) | 0.15, -0.04, 0.00 |
