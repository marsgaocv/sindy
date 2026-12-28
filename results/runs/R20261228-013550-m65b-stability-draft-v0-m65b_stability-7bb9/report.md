# Run report R20261228-013550-m65b-stability-draft-v0-m65b_stability-7bb9

- protocol: `m65b-stability-draft-v0` sha256 `b6ca73825ac6`
- adapter: `m65b_stability` env `sindy-dev` freeze `26747457afa514f9`
- code: `{'commit': '6b1ec6d3dab2b245cb0393ea0c2b77ff813485e0', 'dirty': False, 'dirty_hash': None, 'branch': 'worktree-agent-a45c33c734bc268e5'}`
- state: `completed` counts `{'completed': 24}`

| case | status | metrics | reason |
|---|---|---|---|
| lorenz/forecasting/s9303/r0/preset=full/system.noise=0.0 | completed | t.S_short=4.682, t.S_long=13.41, t.R3=40.92, t.D3=31.48, t.P0=0.1581, t.AR=3.647, t.worker_total_s=94.51, t.harness_wall_s=113.8 |  |
| lorenz/forecasting/s9303/r0/preset=full/system.noise=0.05 | completed | t.S_short=5.186, t.S_long=14.87, t.R3=68.64, t.D3=43.99, t.P0=0.1641, t.AR=3.529, t.worker_total_s=136.6, t.harness_wall_s=155.9 |  |
| lorenz/forecasting/s9303/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.877, t.HT_long=9.445, t.R3=26.03, t.D3=1.243, t.P0=0.1431, t.AR=2.799, t.worker_total_s=41.57, t.harness_wall_s=60.91 |  |
| lorenz/forecasting/s9303/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.897, t.HT_long=10.81, t.R3=29.96, t.D3=1.345, t.P0=0.1394, t.AR=2.732, t.worker_total_s=46.91, t.harness_wall_s=66.03 |  |
| lorenz/forecasting/s9304/r0/preset=full/system.noise=0.0 | completed | t.S_short=4.446, t.S_long=12.87, t.R3=67.53, t.D3=35.66, t.P0=0.1772, t.AR=3.736, t.worker_total_s=124.6, t.harness_wall_s=143.8 |  |
| lorenz/forecasting/s9304/r0/preset=full/system.noise=0.05 | completed | t.S_short=10.36, t.S_long=28.41, t.R3=62.83, t.D3=43.92, t.P0=0.1523, t.AR=2.757, t.worker_total_s=148.8, t.harness_wall_s=168.2 |  |
| lorenz/forecasting/s9304/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.571, t.HT_long=9.412, t.R3=35.8, t.D3=2.476, t.P0=0.2849, t.AR=5.521, t.worker_total_s=55.11, t.harness_wall_s=74.33 |  |
| lorenz/forecasting/s9304/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.824, t.HT_long=11.14, t.R3=43.88, t.D3=2.696, t.P0=0.3133, t.AR=5.928, t.worker_total_s=65.83, t.harness_wall_s=85.23 |  |
| oscillator/forecasting/s9303/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.165, t.HT_long=2.091, t.R3=5.568, t.D3=0.5182, t.P0=0.0311, t.AR=0.5916, t.worker_total_s=9.977, t.harness_wall_s=12.04 |  |
| oscillator/forecasting/s9303/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.091, t.HT_long=1.862, t.R3=5.244, t.D3=0.4917, t.P0=0.0288, t.AR=0.573, t.worker_total_s=9.303, t.harness_wall_s=10.8 |  |
| oscillator/forecasting/s9304/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.138, t.HT_long=1.917, t.R3=4.597, t.D3=0.459, t.P0=0.02705, t.AR=0.5094, t.worker_total_s=8.659, t.harness_wall_s=9.478 |  |
| oscillator/forecasting/s9304/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.07, t.HT_long=1.797, t.R3=4.45, t.D3=0.3701, t.P0=0.02754, t.AR=0.5074, t.worker_total_s=8.234, t.harness_wall_s=9.042 |  |
| rossler/forecasting/s9303/r0/preset=full/system.noise=0.0 | completed | t.S_short=3.702, t.S_long=10.99, t.worker_total_s=14.72, t.harness_wall_s=22.75 |  |
| rossler/forecasting/s9303/r0/preset=full/system.noise=0.05 | completed | t.S_short=4.858, t.S_long=12.59, t.worker_total_s=17.48, t.harness_wall_s=24.84 |  |
| rossler/forecasting/s9303/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=3.123, t.HT_long=16.18, t.R3=25.05, t.D3=1.419, t.P0=0.142, t.AR=2.743, t.worker_total_s=48.7, t.harness_wall_s=55.76 |  |
| rossler/forecasting/s9303/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.63, t.HT_long=9.517, t.R3=25.58, t.D3=1.455, t.P0=0.1466, t.AR=2.887, t.worker_total_s=41.24, t.harness_wall_s=60.82 |  |
| rossler/forecasting/s9304/r0/preset=full/system.noise=0.0 | completed | t.S_short=3.845, t.S_long=10.6, t.worker_total_s=14.48, t.harness_wall_s=37.47 |  |
| rossler/forecasting/s9304/r0/preset=full/system.noise=0.05 | completed | t.S_short=4.979, t.S_long=12.8, t.worker_total_s=17.81, t.harness_wall_s=33.96 |  |
| rossler/forecasting/s9304/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.511, t.HT_long=8.032, t.R3=20.97, t.D3=4.974, t.P0=0.1556, t.AR=2.74, t.worker_total_s=38.41, t.harness_wall_s=45.35 |  |
| rossler/forecasting/s9304/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.664, t.HT_long=9.912, t.R3=25.08, t.D3=1.109, t.P0=0.1354, t.AR=2.521, t.worker_total_s=40.45, t.harness_wall_s=47.62 |  |
| van_der_pol/forecasting/s9303/r0/preset=full/system.noise=0.0 | completed | t.S_short=2.396, t.S_long=9.837, t.worker_total_s=12.24, t.harness_wall_s=15.15 |  |
| van_der_pol/forecasting/s9303/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.378, t.S_long=9.645, t.worker_total_s=12.03, t.harness_wall_s=14.61 |  |
| van_der_pol/forecasting/s9304/r0/preset=full/system.noise=0.0 | completed | t.S_short=2.359, t.S_long=9.69, t.worker_total_s=12.06, t.harness_wall_s=16.11 |  |
| van_der_pol/forecasting/s9304/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.416, t.S_long=9.713, t.worker_total_s=12.14, t.harness_wall_s=16.13 |  |
