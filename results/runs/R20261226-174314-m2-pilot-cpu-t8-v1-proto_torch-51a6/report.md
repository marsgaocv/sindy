# Run report R20261226-174314-m2-pilot-cpu-t8-v1-proto_torch-51a6

- protocol: `m2-pilot-cpu-t8-v1` sha256 `bdab73480627`
- adapter: `proto_torch` env `sindy-pilot` freeze `7970a0b8bafd9397`
- code: `{'commit': 'cf7f71f16791535ba6de8321e2e7599c2f99c33f', 'dirty': True, 'dirty_hash': 'eafeffe3f0a0f16d', 'branch': 'work/m0-m2'}`
- state: `completed_with_failures` counts `{'completed': 3, 'timeout': 2}`

| case | status | metrics | reason |
|---|---|---|---|
| pilot/pilot/s7/r0/cell=burgers_1024x1001 | completed | nx=1024, nt=1001, n_rows=1025024, coef_u_ux=-1, coef_uxx=0.1, n_active=2, exact_recovery=1, peak_rss_mb=735.5, rss_increase_mb=328.2, t.import_numpy_s=0.08532, t.import_torch_s=1.2, t.device_init_s=0.0002149, t.transfer_in_s=0.0002007, t.fit_s=0.05695, t.fit_iqr_s=0.001449, t.worker_total_s=36.86, t.harness_wall_s=39.21 |  |
| pilot/pilot/s7/r0/cell=l96_B1024_D16 | timeout | t.harness_wall_s=3601 | exceeded 3600s |
| pilot/pilot/s7/r0/cell=l96_B32_D16_deg3 | timeout | t.harness_wall_s=3600 | exceeded 3600s |
| pilot/pilot/s7/r0/cell=lor_B1024 | completed | P=10, N=128, B=1024, D=3, underdetermined=0, stlsq_iters=7, ref_subset=16, coef_max_abs_diff_vs_loop=2.97e-12, coef_max_rel_diff_vs_loop=4.149e-12, support_agree_frac_vs_loop=1, support_exact_traj_frac_vs_loop=1, peak_rss_mb=490.2, rss_increase_mb=82.82, t.import_numpy_s=0.05697, t.import_torch_s=1.083, t.device_init_s=0.0001754, t.transfer_in_s=0.0001363, t.features_s=0.003582, t.features_iqr_s=0.0002785, t.fd_s=0.0003475, t.fit_s=0.02653, t.fit_iqr_s=0.0004623, t.transfer_out_s=8.452e-05, t.fit_transfer_inclusive_s=0.02675, t.loop_ref_s_per_traj=0.001305, t.predict_s=0.003268, t.worker_total_s=0.5841, t.harness_wall_s=3.053 |  |
| pilot/pilot/s7/r0/cell=roll_B1024 | completed | rollout_max_abs_diff_vs_np64_rk4=7.105e-15, rk4_integration_err_vs_dop853=2.092e-08, B=1024, steps=64, peak_rss_mb=424.2, rss_increase_mb=16.97, t.import_numpy_s=0.05481, t.import_torch_s=1.11, t.device_init_s=0.0002126, t.rollout_s=0.04901, t.rollout_iqr_s=0.001958, t.worker_total_s=0.6427, t.harness_wall_s=2.586 |  |
