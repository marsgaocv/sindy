# M7 performance and memory baseline (standard profile)

Tool: sindy-bench/tools/perf_baseline.py (MASTER_PLAN §8.4: isolated subprocess per method, 1 BLAS/OMP thread, workers pinned to CPUs 70–71, 2 warm-ups + 7 measured repeats, alternating method order, median, unstable flag when the relative IQR exceeds the tool's limit). Raw: results/perf/m7-standard-v1.json/perf.json. Host load at start/end: not recorded by the tool in this run (review M7-R2-5); the repeated baseline in the addendum records per-case load. Shared host: other users' jobs may run on other cores; 'unstable' flags mark spreads above the limit. Quality fields show the matched-quality check (same task, float64 both).

| case | op | sindy median | pysindy median | ratio py/sindy | flags | quality (sindy / pysindy) | peak RSS MB (sindy / py) |
|---|---|---|---|---|---|---|---|
| library_build | library_build | 0.621 ms | 1.7 ms | 2.74 | unstable:rel_iqr | {"n_features": 10} / {"n_features": 10} | 80 / 302 |
| derivative | derivative | 1.11 ms | 0.819 ms | 0.74 | unstable:rel_iqr | {"rel_err": 0.00020042236337562938} / {"rel_err": 0.00020042236337556292} | 81 / 303 |
| solve | solve | 5.88 ms | 8.97 ms | 1.53 | unstable:rel_iqr | {"rel_residual": 1.727747095634109e-16} / {"rel_residual": 2.7178262479836133e-15} | 83 / 307 |
| fit | fit | 9.3 ms | 11.3 ms | 1.22 |  | {"rel_err": 0.0001415886397458991} / {"rel_err": 0.00014158863974502074} | 84 / 307 |
| predict_one | predict_one | 0.363 ms | 1.72 ms | 4.73 | unstable:rel_iqr | {"rel_err": 0.0001503057790882823} / {"rel_err": 0.00015030577908665719} | 83 / 307 |
| rollout | rollout | 34.1 ms | 1.25e+03 ms | 36.70 | unstable:rel_iqr | {"nrmse": 0.0031129962029375715, "ok": true} / {"nrmse": 0.0031129962073969, "ok": true} | 84 / 308 |
| tuning_grid | tuning_grid | 54 ms | 108 ms | 2.01 | unstable:rel_iqr | {"best_threshold": 0.5, "best_score": 0.9999999844082706} / {"best_threshold": 0.5, "best_score": 0.9999999844082706} | 85 / 307 |
| tuning_native | tuning_native | 5.64e+03 ms | — | — |  | | |
| sweep_state_dim_D6 | fit | 14.1 ms | 22.1 ms | 1.56 |  | {"rel_err": 6.142000601409908e-05} / {"rel_err": 6.142000601414532e-05} | 85 / 308 |
| sweep_state_dim_D12 | fit | 43.2 ms | 81.2 ms | 1.88 |  | {"rel_err": 0.18122745971506032} / {"rel_err": 0.18122745971506032} | 92 / 318 |
| sweep_state_dim_D24 | fit | 182 ms | 450 ms | 2.47 |  | {"rel_err": 0.24903657358456038} / {"rel_err": 0.24903657358456038} | 124 / 350 |
| sweep_state_dim_D48 | fit | 3.11e+03 ms | 6.52e+03 ms | 2.10 |  | {"rel_err": 0.6860361948897763} / {"rel_err": 0.6860361948897763} | 268 / 511 |
| sweep_features_deg2 | fit | 8.42 ms | 11.1 ms | 1.32 | unstable:rel_iqr | {"rel_err": 0.0001415886397458991} / {"rel_err": 0.00014158863974502074} | 85 / 308 |
| sweep_features_deg3 | fit | 15.9 ms | 14.7 ms | 0.93 |  | {"rel_err": 0.00014158863974590656} / {"rel_err": 0.00014158863974502074} | 87 / 311 |
| sweep_features_deg4 | fit | 29.8 ms | 23.9 ms | 0.80 |  | {"rel_err": 0.00014158863974590656} / {"rel_err": 0.00014158863974502074} | 92 / 316 |
| sweep_features_deg5 | fit | 56.6 ms | 34.2 ms | 0.60 | unstable:rel_iqr | {"rel_err": 0.00014158863974590656} / {"rel_err": 0.00014158863974502074} | 97 / 322 |
| sweep_length_T1000 | fit | 2.79 ms | 8.21 ms | 2.94 | unstable:rel_iqr | {"rel_err": 0.00015294096926205615} / {"rel_err": 0.00015294096926568004} | 85 / 305 |
| sweep_length_T4000 | fit | 8.07 ms | 10.5 ms | 1.30 | unstable:rel_iqr | {"rel_err": 0.0001324802082402512} / {"rel_err": 0.0001324802082395023} | 85 / 307 |
| sweep_length_T16000 | fit | 24.1 ms | 21.3 ms | 0.88 |  | {"rel_err": 0.00013241072471804435} / {"rel_err": 0.0001324107247157824} | 91 / 316 |
| sweep_length_T64000 | fit | 69.3 ms | 64.4 ms | 0.93 | unstable:rel_iqr | {"rel_err": 0.00013249682194039946} / {"rel_err": 0.00013249682194586414} | 124 / 350 |
| sweep_systems_B1 | systems | 4.3 ms | 8.3 ms | 1.93 | unstable:rel_iqr | {"rel_err": 0.00015294096926205615} / {"rel_err": 0.00015294096926568004} | 100 / 306 |
| sweep_systems_B4 | systems | 8.84 ms | 30.2 ms | 3.42 | unstable:rel_iqr | {"rel_err": 0.00014741128831667196} / {"rel_err": 0.0001474112883192104} | 100 / 306 |
| sweep_systems_B16 | systems | 34 ms | 121 ms | 3.56 | unstable:rel_iqr | {"rel_err": 0.0001376597342125394} / {"rel_err": 0.00013765973421345242} | 100 / 308 |
| sweep_systems_B64 | systems | 138 ms | 494 ms | 3.58 | unstable:rel_iqr | {"rel_err": 0.00031260477508027055} / {"rel_err": 0.0003126047750805865} | 100 / 319 |
| pde_grid_X64 | pde_fit | 9.42 ms | 13.4 ms | 1.42 |  | {"coef_err": 0.004064731646978709} / {"coef_err": 0.004064731646978431} | 100 / 310 |
| pde_grid_X128 | pde_fit | 16.5 ms | 20.1 ms | 1.22 |  | {"coef_err": 0.0010199112067928173} / {"coef_err": 0.00101991120679365} | 100 / 319 |
| pde_grid_X256 | pde_fit | 29.6 ms | 33.7 ms | 1.14 |  | {"coef_err": 0.00025903093432227964} / {"coef_err": 0.00025903093431520197} | 100 / 334 |
| pde_grid_X512 | pde_fit | 53.4 ms | 61.8 ms | 1.16 | unstable:rel_iqr | {"coef_err": 6.883141705271711e-05} / {"coef_err": 6.883141706812146e-05} | 115 / 364 |

## Addendum (M7 review M7-R9): repeated baseline and memory deltas

Run: `sindy-bench/tools/perf_baseline.py --profile standard --repeat-baseline 3 --gap-seconds 300
--cpus 70,72` at the frozen v2 code (after the v2 baselines finished; host load ≈ 4 on 80 CPUs),
output `results/perf/m7-standard-v1-noise/` (`noise.json`, `run_00..02`). The single-run table
above is superseded for claims by this one. Most cases are still flagged `unstable:rel_iqr`
within a run (millisecond timings on a shared host); the criterion used for claims here is that
the time ratio has the **same direction in all three independent runs**, and the prediction
half-width is reported so no ratio is read more precisely than it is measured.

| case | sindy/pysindy time ratio, 3 runs | geo-mean | speed-up (pysindy/sindy) | direction consistent | 95 % PI half-width of ratio |
|---|---|---|---|---|---|
| library_build | 0.47, 0.38, 0.37 | 0.40 | 2.47× | yes | ±97 % |
| derivative | 1.60, 1.42, 1.16 | 1.38 | 0.72× | yes | ±122 % |
| solve | 0.82, 0.83, 0.80 | 0.82 | 1.23× | yes | ±12 % |
| fit | 0.60, 0.76, 0.49 | 0.60 | 1.66× | yes | ±200 % |
| predict_one | 0.23, 0.21, 0.19 | 0.21 | 4.84× | yes | ±65 % |
| rollout | 0.03, 0.03, 0.03 | 0.03 | 37.50× | yes | ±7 % |
| tuning_grid | 0.64, 0.48, 0.64 | 0.58 | 1.72× | yes | ±129 % |
| sweep_state_dim_D6 | 0.42, 0.64, 0.66 | 0.56 | 1.78× | yes | ±255 % |
| sweep_state_dim_D12 | 0.77, 0.54, 0.52 | 0.60 | 1.67× | yes | ±199 % |
| sweep_state_dim_D24 | 0.39, 0.50, 0.39 | 0.43 | 2.34× | yes | ±104 % |
| sweep_state_dim_D48 | 0.49, 0.48, 0.48 | 0.48 | 2.07× | yes | ±5 % |
| sweep_features_deg2 | 0.85, 0.74, 0.85 | 0.81 | 1.23× | yes | ±50 % |
| sweep_features_deg3 | 1.10, 1.08, 1.08 | 1.09 | 0.92× | yes | ±4 % |
| sweep_features_deg4 | 1.22, 1.26, 1.24 | 1.24 | 0.81× | yes | ±8 % |
| sweep_features_deg5 | 1.63, 1.65, 1.70 | 1.66 | 0.60× | yes | ±12 % |
| sweep_length_T1000 | 0.53, 0.48, 0.48 | 0.50 | 2.01× | yes | ±34 % |
| sweep_length_T4000 | 0.75, 0.75, 0.53 | 0.67 | 1.50× | yes | ±162 % |
| sweep_length_T16000 | 1.11, 1.15, 1.14 | 1.13 | 0.88× | yes | ±10 % |
| sweep_length_T64000 | 1.03, 1.07, 1.12 | 1.07 | 0.93× | yes | ±23 % |
| sweep_systems_B1 | 0.48, 0.48, 0.47 | 0.47 | 2.11× | yes | ±7 % |
| sweep_systems_B4 | 0.30, 0.30, 0.30 | 0.30 | 3.36× | yes | ±5 % |
| sweep_systems_B16 | 0.46, 0.27, 0.28 | 0.33 | 3.06× | yes | ±327 % |
| sweep_systems_B64 | 0.35, 0.25, 0.32 | 0.31 | 3.26× | yes | ±136 % |
| pde_grid_X64 | 0.72, 0.69, 0.72 | 0.71 | 1.41× | yes | ±12 % |
| pde_grid_X128 | 0.83, 0.82, 0.82 | 0.83 | 1.21× | yes | ±4 % |
| pde_grid_X256 | 0.90, 0.90, 0.90 | 0.90 | 1.11× | yes | ±1 % |
| pde_grid_X512 | 0.75, 0.92, 0.65 | 0.76 | 1.31× | yes | ±139 % |

**Status of these numbers (re-review M7-R2-1, R2-2): direction-only pilot measurements, not
claims.** The timing noise is bimodal within single runs and undiagnosed (CPUs 70/72 share
physical cores with 30/32; CPU governor `ondemand`); 22, 18 and 15 of 28 cases are flagged
unstable in the three runs. The "same direction in all three runs" reading above was not a
registered rule. Directions observed (no magnitude is claimed): ours faster on rollout,
multi-system fits, large state dimension, predict, solve and PDE grids; ours slower at degree 5
and on the derivative step; degree 3 and long series are within noise. These directions only
guide where RSI-I may look; the RSI-I margins need the design's N = 10 runs in ≥ 3 windows on
isolated physical cores with a fixed governor (M8 stage 0, H-8).

**Memory.** Peak RSS is dominated by the import footprint (ours ≈ 80–100 MB, PySINDy ≈ 300 MB with
scikit-learn). The workload's own memory is the peak minus the RSS after setup (data and imports
loaded). `ru_maxrss` is monotone within a worker process, so when a worker has already run a
larger case, the delta is a lower bound. From run_00:

| case | sindy: post-import / peak (MB) | Δ over setup | pysindy: post-import / peak (MB) | Δ over setup |
|---|---|---|---|---|
| library_build | 79 / 80 | 1 | 301 / 302 | 1 |
| derivative | 80 / 80 | 0 | 301 / 302 | 1 |
| solve | 80 / 83 | 3 | 302 / 307 | 6 |
| fit | 80 / 84 | 4 | 301 / 307 | 6 |
| predict_one | 84 / 84 | 0 | 306 / 306 | 0 |
| rollout | 84 / 84 | 0 | 307 / 309 | 2 |
| tuning_grid | 80 / 84 | 4 | 301 / 307 | 6 |
| tuning_native | 80 / 121 | 41 | — | — |
| sweep_state_dim_D6 | 80 / 84 | 4 | 301 / 308 | 7 |
| sweep_state_dim_D12 | 80 / 93 | 12 | 303 / 319 | 16 |
| sweep_state_dim_D24 | 82 / 124 | 42 | 303 / 350 | 47 |
| sweep_state_dim_D48 | 84 / 267 | 183 | 305 / 511 | 206 |
| sweep_features_deg2 | 84 / 84 | 0 | 302 / 308 | 6 |
| sweep_features_deg3 | 84 / 88 | 3 | 302 / 310 | 9 |
| sweep_features_deg4 | 84 / 91 | 7 | 302 / 315 | 13 |
| sweep_features_deg5 | 84 / 97 | 13 | 302 / 321 | 19 |
| sweep_length_T1000 | 84 / 84 | 0 | 301 / 303 | 2 |
| sweep_length_T4000 | 84 / 84 | 0 | 301 / 307 | 6 |
| sweep_length_T16000 | 84 / 92 | 8 | 303 / 315 | 13 |
| sweep_length_T64000 | 100 / 124 | 25 | 308 / 350 | 42 |
| sweep_systems_B1 | 100 / 100 | 0 | 300 / 304 | 4 |
| sweep_systems_B4 | 100 / 100 | 0 | 301 / 305 | 4 |
| sweep_systems_B16 | 100 / 100 | 0 | 302 / 309 | 6 |
| sweep_systems_B64 | 100 / 100 | 0 | 304 / 318 | 14 |
| pde_grid_X64 | 100 / 100 | 0 | 302 / 311 | 10 |
| pde_grid_X128 | 100 / 100 | 0 | 301 / 319 | 17 |
| pde_grid_X256 | 100 / 100 | 0 | 301 / 334 | 32 |
| pde_grid_X512 | 100 / 115 | 15 | 303 / 364 | 61 |

Workload deltas (lower bounds, no tracemalloc; review M7-R2-3) are comparable or smaller for ours in every case where both are measured (largest:
D = 48, 183 MB vs 206 MB; PDE X512, 15 MB vs 61 MB).
