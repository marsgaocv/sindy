# M7 performance and memory baseline (standard profile)

Tool: sindy-bench/tools/perf_baseline.py (MASTER_PLAN §8.4: isolated subprocess per method, 1 BLAS/OMP thread, workers pinned to CPUs 70–71, 2 warm-ups + 7 measured repeats, alternating method order, median, unstable flag when the relative IQR exceeds the tool's limit). Raw: results/perf/m7-standard-v1.json/perf.json. Host load at start/end: None / None. Shared host: other users' jobs may run on other cores; 'unstable' flags mark spreads above the limit. Quality fields show the matched-quality check (same task, float64 both).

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
