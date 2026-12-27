# Run report R20261226-195717-m2-pilot-ref-v1-reference-65b7

- protocol: `m2-pilot-ref-v1` sha256 `6a8334cef078`
- adapter: `reference` env `sindy-ref` freeze `b40e4c8755951e3f`
- code: `{'commit': '374ec4d5f836013861880772635b948f6079ec2f', 'dirty': False, 'dirty_hash': None, 'branch': 'work/m0-m2'}`
- state: `completed` counts `{'completed': 10, 'unsupported': 1}`

| case | status | metrics | reason |
|---|---|---|---|
| pilot/pilot/s7/r0/cell=burgers_1024x1001 | completed | nx=1024, nt=1001, coef_u_ux=-1, coef_uxx=0.1, exact_recovery=1, peak_rss_mb=890.4, t.fit_s=0.9454, t.fit_iqr_s=0.01684, t.worker_total_s=46.4, t.harness_wall_s=48.93 |  |
| pilot/pilot/s7/r0/cell=burgers_256x101 | completed | nx=256, nt=101, coef_u_ux=-1.001, coef_uxx=0.1003, exact_recovery=1, peak_rss_mb=317.8, t.fit_s=0.01953, t.fit_iqr_s=0.00153, t.worker_total_s=7.37, t.harness_wall_s=10.01 |  |
| pilot/pilot/s7/r0/cell=l96_B1_D16 | completed | B=1, P=153, peak_rss_mb=305.6, t.fit_s=0.06139, t.fit_iqr_s=0.003557, t.worker_total_s=0.681, t.harness_wall_s=3.541 |  |
| pilot/pilot/s7/r0/cell=lor_B1024 | completed | B=1024, P=10, peak_rss_mb=306.7, t.fit_s=10.11, t.fit_iqr_s=0.1478, t.worker_total_s=41.23, t.harness_wall_s=43.95 |  |
| pilot/pilot/s7/r0/cell=lor_B32 | completed | B=32, P=10, peak_rss_mb=303.6, t.fit_s=0.3088, t.fit_iqr_s=0.02267, t.worker_total_s=2.922, t.harness_wall_s=5.611 |  |
| pilot/pilot/s7/r0/cell=lor_T128 | completed | B=1, P=10, peak_rss_mb=302.4, t.fit_s=0.01081, t.fit_iqr_s=0.0004656, t.worker_total_s=0.1202, t.harness_wall_s=3.506 |  |
| pilot/pilot/s7/r0/cell=lor_T2048 | completed | B=1, P=10, peak_rss_mb=302.6, t.fit_s=0.01107, t.fit_iqr_s=0.00129, t.worker_total_s=0.3697, t.harness_wall_s=3.767 |  |
| pilot/pilot/s7/r0/cell=osc_T128 | completed | B=1, P=6, peak_rss_mb=301.2, t.fit_s=0.006247, t.fit_iqr_s=0.0001711, t.worker_total_s=0.06713, t.harness_wall_s=3.395 |  |
| pilot/pilot/s7/r0/cell=osc_T2048 | completed | B=1, P=6, peak_rss_mb=303.4, t.fit_s=0.006213, t.fit_iqr_s=0.0004043, t.worker_total_s=0.1135, t.harness_wall_s=3.355 |  |
| pilot/pilot/s7/r0/cell=roll_B1 | completed | peak_rss_mb=304.1, t.rollout_s=0.169, t.rollout_iqr_s=0.002073, t.worker_total_s=1.655, t.harness_wall_s=4.448 |  |
| pilot/pilot/s7/r0/cell=roll_B1024 | unsupported | t.worker_total_s=0.0002394, t.harness_wall_s=2.648 | NotImplementedError: PySINDy simulate has no batched rollout |
