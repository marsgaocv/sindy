# Run report R20261227-225154-m6c-pilot-draft-v0-m6c_pilot-3455

- protocol: `m6c-pilot-draft-v0` sha256 `61fb1cc6a70c`
- adapter: `m6c_pilot` env `sindy-dev` freeze `26747457afa514f9`
- code: `{'commit': 'c5b18f76a587d907a6e41e42cba14e8b4282b95e', 'dirty': False, 'dirty_hash': None, 'branch': 'work/m6'}`
- state: `completed` counts `{'completed': 8}`

| case | status | metrics | reason |
|---|---|---|---|
| lorenz/forecasting/s9101/r0/preset=full/system.noise=0.01 | completed | t.D0=0.2103, t.SD=6.762, t.SF=6.267, t.pool_refit_forecast=4.872, t.DF=20.62, t.B0=0.1484, t.B1=0.2406, t.CX0=0.09482, t.CXT=8.893, t.CB0=0.1157, t.CB1=0.1655, t.worker_total_s=48.5, t.harness_wall_s=60.34 |  |
| lorenz/forecasting/s9101/r0/preset=partial/system.noise=0.01 | completed | t.H0=0.2552, t.HT=1.391, t.DF=155.6, t.B0=0.1565, t.B1=0.2127, t.CX0=0.1715, t.CXT=0.6573, t.CB0=0.1024, t.CB1=0.1568, t.worker_total_s=158.7, t.harness_wall_s=170.4 |  |
| lorenz/forecasting/s9102/r0/preset=full/system.noise=0.01 | completed | t.D0=0.1979, t.SD=9.854, t.SF=8.254, t.pool_refit_forecast=15.87, t.DF=16.46, t.B0=0.145, t.B1=0.268, t.CX0=0.1386, t.CXT=8.894, t.CB0=0.1112, t.CB1=0.165, t.worker_total_s=60.49, t.harness_wall_s=72.34 |  |
| lorenz/forecasting/s9102/r0/preset=partial/system.noise=0.01 | completed | t.H0=0.2263, t.HT=1.675, t.DF=163.6, t.B0=0.1385, t.B1=0.2144, t.CX0=0.1146, t.CXT=0.6697, t.CB0=0.1039, t.CB1=0.1905, t.worker_total_s=167, t.harness_wall_s=178.9 |  |
| oscillator/forecasting/s9101/r0/preset=full/system.noise=0.01 | completed | t.D0=0.03816, t.SD=3.332, t.SF=2.858, t.pool_refit_forecast=4.003, t.DF=0.8442, t.B0=0.04216, t.B1=0.1029, t.CX0=0.01739, t.CXT=5.187, t.CB0=0.02333, t.CB1=0.03497, t.worker_total_s=16.53, t.harness_wall_s=20.28 |  |
| oscillator/forecasting/s9101/r0/preset=partial/system.noise=0.01 | completed | t.H0=0.06945, t.HT=1.17, t.DF=4.723, t.B0=0.02789, t.B1=0.08223, t.CX0=0.0454, t.CXT=0.6043, t.CB0=0.02143, t.CB1=0.03487, t.worker_total_s=6.789, t.harness_wall_s=9.407 |  |
| oscillator/forecasting/s9102/r0/preset=full/system.noise=0.01 | completed | t.D0=0.03861, t.SD=3.36, t.SF=2.919, t.pool_refit_forecast=4.197, t.DF=0.8648, t.B0=0.03358, t.B1=0.09125, t.CX0=0.01978, t.CXT=5.195, t.CB0=0.02536, t.CB1=0.03696, t.worker_total_s=16.83, t.harness_wall_s=20.43 |  |
| oscillator/forecasting/s9102/r0/preset=partial/system.noise=0.01 | completed | t.H0=0.06239, t.HT=1.129, t.DF=4.749, t.B0=0.02924, t.B1=0.08517, t.CX0=0.04692, t.CXT=0.5853, t.CB0=0.02559, t.CB1=0.04305, t.worker_total_s=6.766, t.harness_wall_s=9.875 |  |
