# Run report R20261228-015307-m65b-stability-draft-v0-m65b_stability-15ef

- protocol: `m65b-stability-draft-v0` sha256 `b6ca73825ac6`
- adapter: `m65b_stability` env `sindy-dev` freeze `26747457afa514f9`
- code: `{'commit': '2ca5466743132dbeeb914c4f396cf6c354f88f8d', 'dirty': False, 'dirty_hash': None, 'branch': 'work/m7'}`
- state: `completed` counts `{'completed': 24}`

| case | status | metrics | reason |
|---|---|---|---|
| lorenz/forecasting/s9303/r0/preset=full/system.noise=0.0 | completed | t.S_short=4.481, t.S_long=11.05, t.R3=37.47, t.D3=30.83, t.P0=0.1579, t.AR=3.399, t.worker_total_s=87.57, t.harness_wall_s=107 |  |
| lorenz/forecasting/s9303/r0/preset=full/system.noise=0.05 | completed | t.S_short=4.978, t.S_long=12.49, t.R3=65.89, t.D3=40.26, t.P0=0.1503, t.AR=2.893, t.worker_total_s=126.9, t.harness_wall_s=146.2 |  |
| lorenz/forecasting/s9303/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=2.029, t.HT_long=7.979, t.R3=21.55, t.D3=1.178, t.P0=0.1391, t.AR=2.753, t.worker_total_s=35.66, t.harness_wall_s=54.98 |  |
| lorenz/forecasting/s9303/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=2.05, t.HT_long=9.312, t.R3=26.24, t.D3=1.397, t.P0=0.1412, t.AR=2.67, t.worker_total_s=41.84, t.harness_wall_s=61.16 |  |
| lorenz/forecasting/s9304/r0/preset=full/system.noise=0.0 | completed | t.S_short=4.293, t.S_long=10.79, t.R3=35.61, t.D3=27.03, t.P0=0.1594, t.AR=3.672, t.worker_total_s=81.75, t.harness_wall_s=101.1 |  |
| lorenz/forecasting/s9304/r0/preset=full/system.noise=0.05 | completed | t.S_short=4.832, t.S_long=11.92, t.R3=58.68, t.D3=41.53, t.P0=0.1386, t.AR=2.616, t.worker_total_s=119.9, t.harness_wall_s=139.4 |  |
| lorenz/forecasting/s9304/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.647, t.HT_long=7.814, t.R3=21.57, t.D3=1.285, t.P0=0.1388, t.AR=2.747, t.worker_total_s=35.23, t.harness_wall_s=54.56 |  |
| lorenz/forecasting/s9304/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.971, t.HT_long=9.239, t.R3=26.07, t.D3=1.293, t.P0=0.1512, t.AR=2.677, t.worker_total_s=41.43, t.harness_wall_s=60.8 |  |
| oscillator/forecasting/s9303/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.153, t.HT_long=2.017, t.R3=5.286, t.D3=0.5104, t.P0=0.02911, t.AR=0.5832, t.worker_total_s=9.591, t.harness_wall_s=11.17 |  |
| oscillator/forecasting/s9303/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.054, t.HT_long=1.748, t.R3=4.769, t.D3=0.4432, t.P0=0.02761, t.AR=0.506, t.worker_total_s=8.56, t.harness_wall_s=9.408 |  |
| oscillator/forecasting/s9304/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.24, t.HT_long=2.136, t.R3=5.065, t.D3=0.4446, t.P0=0.03074, t.AR=0.5676, t.worker_total_s=9.496, t.harness_wall_s=10.35 |  |
| oscillator/forecasting/s9304/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.084, t.HT_long=1.8, t.R3=4.38, t.D3=0.3967, t.P0=0.02755, t.AR=0.5161, t.worker_total_s=8.217, t.harness_wall_s=8.986 |  |
| rossler/forecasting/s9303/r0/preset=full/system.noise=0.0 | completed | t.S_short=3.765, t.S_long=10.71, t.worker_total_s=14.51, t.harness_wall_s=50.71 |  |
| rossler/forecasting/s9303/r0/preset=full/system.noise=0.05 | completed | t.S_short=4.56, t.S_long=12.4, t.worker_total_s=16.99, t.harness_wall_s=52.87 |  |
| rossler/forecasting/s9303/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.571, t.HT_long=8.206, t.R3=20.98, t.D3=1.26, t.P0=0.1415, t.AR=2.651, t.worker_total_s=34.84, t.harness_wall_s=70.05 |  |
| rossler/forecasting/s9303/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.709, t.HT_long=9.089, t.R3=22.93, t.D3=1.3, t.P0=0.1317, t.AR=2.422, t.worker_total_s=37.61, t.harness_wall_s=72.06 |  |
| rossler/forecasting/s9304/r0/preset=full/system.noise=0.0 | completed | t.S_short=3.721, t.S_long=10.44, t.worker_total_s=14.19, t.harness_wall_s=27.15 |  |
| rossler/forecasting/s9304/r0/preset=full/system.noise=0.05 | completed | t.S_short=4.1, t.S_long=12.21, t.worker_total_s=16.34, t.harness_wall_s=51.07 |  |
| rossler/forecasting/s9304/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.252, t.HT_long=8.371, t.R3=19.42, t.D3=3.828, t.P0=0.1368, t.AR=2.505, t.worker_total_s=35.54, t.harness_wall_s=73.5 |  |
| rossler/forecasting/s9304/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.649, t.HT_long=9.644, t.R3=21.41, t.D3=1.087, t.P0=0.1347, t.AR=2.459, t.worker_total_s=36.41, t.harness_wall_s=75.08 |  |
| van_der_pol/forecasting/s9303/r0/preset=full/system.noise=0.0 | completed | t.S_short=2.028, t.S_long=9.445, t.worker_total_s=11.48, t.harness_wall_s=27.78 |  |
| van_der_pol/forecasting/s9303/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.304, t.S_long=9.315, t.worker_total_s=11.62, t.harness_wall_s=25.06 |  |
| van_der_pol/forecasting/s9304/r0/preset=full/system.noise=0.0 | completed | t.S_short=2.335, t.S_long=9.648, t.worker_total_s=11.99, t.harness_wall_s=23.4 |  |
| van_der_pol/forecasting/s9304/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.378, t.S_long=9.811, t.worker_total_s=12.19, t.harness_wall_s=19.92 |  |
