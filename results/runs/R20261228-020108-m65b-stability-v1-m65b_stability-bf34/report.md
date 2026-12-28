# Run report R20261228-020108-m65b-stability-v1-m65b_stability-bf34

- protocol: `m65b-stability-v1` sha256 `1fea5e7a8115`
- adapter: `m65b_stability` env `sindy-dev` freeze `26747457afa514f9`
- code: `{'commit': '07aadfa90a7e59fa008d2812792d2a56ca60d362', 'dirty': False, 'dirty_hash': None, 'branch': 'work/m7'}`
- state: `completed` counts `{'completed': 270}`

| case | status | metrics | reason |
|---|---|---|---|
| lorenz/forecasting/s6201/r0/preset=full/system.noise=0.0 | completed | t.S_short=14.36, t.S_long=41.15, t.R3=159.2, t.D3=112.1, t.P0=0.6781, t.AR=14.57, t.worker_total_s=342.8, t.harness_wall_s=389.7 |  |
| lorenz/forecasting/s6201/r0/preset=full/system.noise=0.01 | completed | t.S_short=15.16, t.S_long=43.31, t.R3=250.7, t.D3=175.6, t.P0=0.665, t.AR=14.24, t.worker_total_s=500.4, t.harness_wall_s=546.3 |  |
| lorenz/forecasting/s6201/r0/preset=full/system.noise=0.05 | completed | t.S_short=16.48, t.S_long=46.1, t.R3=234.2, t.D3=167, t.P0=0.6697, t.AR=14.49, t.worker_total_s=479.6, t.harness_wall_s=526.7 |  |
| lorenz/forecasting/s6201/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.359, t.HT_long=31.94, t.R3=85.18, t.D3=5.327, t.P0=0.5285, t.AR=10.95, t.worker_total_s=139.3, t.harness_wall_s=186.2 |  |
| lorenz/forecasting/s6201/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.718, t.HT_long=37.61, t.R3=102.4, t.D3=5.103, t.P0=0.5458, t.AR=11.32, t.worker_total_s=163.8, t.harness_wall_s=210.5 |  |
| lorenz/forecasting/s6201/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.925, t.HT_long=38.44, t.R3=95.07, t.D3=5.174, t.P0=0.5123, t.AR=10.06, t.worker_total_s=156.3, t.harness_wall_s=203.2 |  |
| lorenz/forecasting/s6202/r0/preset=full/system.noise=0.0 | completed | t.S_short=14.09, t.S_long=39.84, t.R3=147.6, t.D3=121.8, t.P0=0.686, t.AR=13.91, t.worker_total_s=338.7, t.harness_wall_s=385.6 |  |
| lorenz/forecasting/s6202/r0/preset=full/system.noise=0.01 | completed | t.S_short=15.27, t.S_long=41.93, t.R3=227.2, t.D3=159.4, t.P0=0.6772, t.AR=14.26, t.worker_total_s=459.5, t.harness_wall_s=506.5 |  |
| lorenz/forecasting/s6202/r0/preset=full/system.noise=0.05 | completed | t.S_short=16.82, t.S_long=45.4, t.R3=262, t.D3=163.6, t.P0=0.682, t.AR=14.27, t.worker_total_s=503.3, t.harness_wall_s=550.3 |  |
| lorenz/forecasting/s6202/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.285, t.HT_long=31.56, t.R3=83.07, t.D3=4.77, t.P0=0.5497, t.AR=10.39, t.worker_total_s=135.7, t.harness_wall_s=182.5 |  |
| lorenz/forecasting/s6202/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.893, t.HT_long=35.79, t.R3=95.59, t.D3=4.533, t.P0=0.5389, t.AR=10.7, t.worker_total_s=154.1, t.harness_wall_s=201 |  |
| lorenz/forecasting/s6202/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=5.988, t.HT_long=34.56, t.R3=94.17, t.D3=5.13, t.P0=0.3851, t.AR=10.85, t.worker_total_s=151.2, t.harness_wall_s=198 |  |
| lorenz/forecasting/s6203/r0/preset=full/system.noise=0.0 | completed | t.S_short=16.72, t.S_long=43.91, t.R3=167.1, t.D3=112.5, t.P0=0.6815, t.AR=14.68, t.worker_total_s=356.3, t.harness_wall_s=403.4 |  |
| lorenz/forecasting/s6203/r0/preset=full/system.noise=0.01 | completed | t.S_short=18.18, t.S_long=48.83, t.R3=277.9, t.D3=165.2, t.P0=0.6525, t.AR=13.98, t.worker_total_s=525.5, t.harness_wall_s=572.5 |  |
| lorenz/forecasting/s6203/r0/preset=full/system.noise=0.05 | completed | t.S_short=19.57, t.S_long=51.48, t.R3=284.4, t.D3=165, t.P0=0.6762, t.AR=14.41, t.worker_total_s=536, t.harness_wall_s=583 |  |
| lorenz/forecasting/s6203/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.458, t.HT_long=30.54, t.R3=82.98, t.D3=3.897, t.P0=0.3581, t.AR=8.749, t.worker_total_s=132.1, t.harness_wall_s=178.6 |  |
| lorenz/forecasting/s6203/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.577, t.HT_long=33.85, t.R3=88.49, t.D3=7.145, t.P0=0.5153, t.AR=9.812, t.worker_total_s=146.5, t.harness_wall_s=149.8 |  |
| lorenz/forecasting/s6203/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=5.229, t.HT_long=36.91, t.R3=95.76, t.D3=7.102, t.P0=0.5683, t.AR=10.4, t.worker_total_s=156.1, t.harness_wall_s=159.4 |  |
| lorenz/forecasting/s6204/r0/preset=full/system.noise=0.0 | completed | t.S_short=14.02, t.S_long=42.38, t.R3=134.7, t.D3=130.1, t.P0=0.6577, t.AR=14.1, t.worker_total_s=336.7, t.harness_wall_s=340.1 |  |
| lorenz/forecasting/s6204/r0/preset=full/system.noise=0.01 | completed | t.S_short=16.72, t.S_long=43.62, t.R3=265.4, t.D3=211.2, t.P0=0.6442, t.AR=8.424, t.worker_total_s=546.5, t.harness_wall_s=549.9 |  |
| lorenz/forecasting/s6204/r0/preset=full/system.noise=0.05 | completed | t.S_short=18.16, t.S_long=46.36, t.R3=267.6, t.D3=176.8, t.P0=0.6851, t.AR=13.54, t.worker_total_s=523.9, t.harness_wall_s=527.4 |  |
| lorenz/forecasting/s6204/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.406, t.HT_long=30.95, t.R3=84.63, t.D3=5.434, t.P0=0.5664, t.AR=10.25, t.worker_total_s=137.3, t.harness_wall_s=140.5 |  |
| lorenz/forecasting/s6204/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.685, t.HT_long=33.37, t.R3=94.76, t.D3=5.256, t.P0=0.502, t.AR=10.7, t.worker_total_s=151.4, t.harness_wall_s=154.8 |  |
| lorenz/forecasting/s6204/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.45, t.HT_long=34.13, t.R3=99.93, t.D3=4.983, t.P0=0.5706, t.AR=11.07, t.worker_total_s=157.3, t.harness_wall_s=160.5 |  |
| lorenz/forecasting/s6205/r0/preset=full/system.noise=0.0 | completed | t.S_short=14.43, t.S_long=40.12, t.R3=134.2, t.D3=116.6, t.P0=0.6929, t.AR=14.3, t.worker_total_s=321.1, t.harness_wall_s=324.7 |  |
| lorenz/forecasting/s6205/r0/preset=full/system.noise=0.01 | completed | t.S_short=13.39, t.S_long=40.68, t.R3=220, t.D3=191.6, t.P0=0.6897, t.AR=14.35, t.worker_total_s=481.5, t.harness_wall_s=484.6 |  |
| lorenz/forecasting/s6205/r0/preset=full/system.noise=0.05 | completed | t.S_short=15.74, t.S_long=40.67, t.R3=251.6, t.D3=165.5, t.P0=0.645, t.AR=13.56, t.worker_total_s=488.5, t.harness_wall_s=492.1 |  |
| lorenz/forecasting/s6205/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=6.576, t.HT_long=33.2, t.R3=90.29, t.D3=6.272, t.P0=0.5467, t.AR=10.06, t.worker_total_s=147, t.harness_wall_s=150.3 |  |
| lorenz/forecasting/s6205/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=7.359, t.HT_long=33.88, t.R3=102.7, t.D3=5.511, t.P0=0.5704, t.AR=10.6, t.worker_total_s=160.7, t.harness_wall_s=164 |  |
| lorenz/forecasting/s6205/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.861, t.HT_long=33.54, t.R3=96.15, t.D3=5.771, t.P0=0.5161, t.AR=10.7, t.worker_total_s=153.7, t.harness_wall_s=157 |  |
| lorenz/forecasting/s6206/r0/preset=full/system.noise=0.0 | completed | t.S_short=15.05, t.S_long=40.9, t.R3=144.8, t.D3=122.1, t.P0=0.6251, t.AR=13.57, t.worker_total_s=337.6, t.harness_wall_s=341.2 |  |
| lorenz/forecasting/s6206/r0/preset=full/system.noise=0.01 | completed | t.S_short=15.98, t.S_long=40.15, t.R3=235.9, t.D3=181.1, t.P0=0.6784, t.AR=14.32, t.worker_total_s=488.9, t.harness_wall_s=492.4 |  |
| lorenz/forecasting/s6206/r0/preset=full/system.noise=0.05 | completed | t.S_short=14.35, t.S_long=45.04, t.R3=228.4, t.D3=307.8, t.P0=0.6209, t.AR=12.66, t.worker_total_s=609.7, t.harness_wall_s=615.9 |  |
| lorenz/forecasting/s6206/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.14, t.HT_long=28.09, t.R3=84.41, t.D3=5.571, t.P0=0.5595, t.AR=11.41, t.worker_total_s=135.3, t.harness_wall_s=141.2 |  |
| lorenz/forecasting/s6206/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.974, t.HT_long=33.88, t.R3=102.4, t.D3=5.458, t.P0=0.6301, t.AR=11.76, t.worker_total_s=161.2, t.harness_wall_s=164.7 |  |
| lorenz/forecasting/s6206/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.329, t.HT_long=34.12, t.R3=102.2, t.D3=5.743, t.P0=0.6319, t.AR=12.26, t.worker_total_s=161.4, t.harness_wall_s=164.4 |  |
| lorenz/forecasting/s6207/r0/preset=full/system.noise=0.0 | completed | t.S_short=14.31, t.S_long=39.24, t.R3=145.7, t.D3=126.5, t.P0=0.6973, t.AR=14.69, t.worker_total_s=342, t.harness_wall_s=345.5 |  |
| lorenz/forecasting/s6207/r0/preset=full/system.noise=0.01 | completed | t.S_short=15.15, t.S_long=40.57, t.R3=236.8, t.D3=298.7, t.P0=0.6653, t.AR=14.11, t.worker_total_s=606.6, t.harness_wall_s=609.9 |  |
| lorenz/forecasting/s6207/r0/preset=full/system.noise=0.05 | completed | t.S_short=16.26, t.S_long=42.29, t.R3=253.3, t.D3=173.4, t.P0=0.6196, t.AR=13.65, t.worker_total_s=500.2, t.harness_wall_s=503.6 |  |
| lorenz/forecasting/s6207/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.379, t.HT_long=32.68, t.R3=97.41, t.D3=5.582, t.P0=0.5662, t.AR=11.04, t.worker_total_s=152.8, t.harness_wall_s=156.2 |  |
| lorenz/forecasting/s6207/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.799, t.HT_long=35.5, t.R3=111.5, t.D3=5.922, t.P0=0.5387, t.AR=10.53, t.worker_total_s=170.9, t.harness_wall_s=174.2 |  |
| lorenz/forecasting/s6207/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=7.736, t.HT_long=35.34, t.R3=97.12, t.D3=5.308, t.P0=0.5208, t.AR=10.62, t.worker_total_s=156.7, t.harness_wall_s=164 |  |
| lorenz/forecasting/s6208/r0/preset=full/system.noise=0.0 | completed | t.S_short=17.13, t.S_long=41.49, t.R3=174.9, t.D3=114.9, t.P0=0.6498, t.AR=13.57, t.worker_total_s=363.4, t.harness_wall_s=370 |  |
| lorenz/forecasting/s6208/r0/preset=full/system.noise=0.01 | completed | t.S_short=14.21, t.S_long=35.64, t.R3=125.5, t.D3=114.7, t.P0=0.6912, t.AR=14.46, t.worker_total_s=306, t.harness_wall_s=310.1 |  |
| lorenz/forecasting/s6208/r0/preset=full/system.noise=0.05 | completed | t.S_short=15.05, t.S_long=32.79, t.R3=142.2, t.D3=149.2, t.P0=0.6809, t.AR=14.1, t.worker_total_s=354.7, t.harness_wall_s=358.3 |  |
| lorenz/forecasting/s6208/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.982, t.HT_long=32.06, t.R3=86.16, t.D3=6.678, t.P0=0.5748, t.AR=11.62, t.worker_total_s=143.2, t.harness_wall_s=148.9 |  |
| lorenz/forecasting/s6208/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=5.428, t.HT_long=32.34, t.R3=93.27, t.D3=5.473, t.P0=0.5722, t.AR=11.1, t.worker_total_s=148.3, t.harness_wall_s=153.4 |  |
| lorenz/forecasting/s6208/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.399, t.HT_long=32.48, t.R3=99.92, t.D3=5.358, t.P0=0.5398, t.AR=10.72, t.worker_total_s=155.6, t.harness_wall_s=158.9 |  |
| lorenz/forecasting/s6209/r0/preset=full/system.noise=0.0 | completed | t.S_short=20.02, t.S_long=50.1, t.R3=195.1, t.D3=126.1, t.P0=0.6718, t.AR=14.36, t.worker_total_s=407.1, t.harness_wall_s=410.5 |  |
| lorenz/forecasting/s6209/r0/preset=full/system.noise=0.01 | completed | t.S_short=15.17, t.S_long=40.54, t.R3=127.1, t.D3=70.79, t.P0=0.6379, t.AR=14.44, t.worker_total_s=269.4, t.harness_wall_s=272.8 |  |
| lorenz/forecasting/s6209/r0/preset=full/system.noise=0.05 | completed | t.S_short=14.23, t.S_long=32.68, t.R3=269.9, t.D3=152.4, t.P0=0.6222, t.AR=14.4, t.worker_total_s=484.9, t.harness_wall_s=489.5 |  |
| lorenz/forecasting/s6209/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=6.699, t.HT_long=34.57, t.R3=89.37, t.D3=19.87, t.P0=0.6068, t.AR=11.09, t.worker_total_s=162.3, t.harness_wall_s=166.6 |  |
| lorenz/forecasting/s6209/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.286, t.HT_long=31.07, t.R3=87.72, t.D3=20.1, t.P0=0.5724, t.AR=11.22, t.worker_total_s=157.1, t.harness_wall_s=160.4 |  |
| lorenz/forecasting/s6209/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.693, t.HT_long=36.05, t.R3=99.02, t.D3=20.13, t.P0=0.5781, t.AR=11.77, t.worker_total_s=174.4, t.harness_wall_s=177.7 |  |
| lorenz/forecasting/s6210/r0/preset=full/system.noise=0.0 | completed | t.S_short=18.28, t.S_long=45.33, t.R3=197.3, t.D3=117.2, t.P0=0.6992, t.AR=14.49, t.worker_total_s=394, t.harness_wall_s=397.5 |  |
| lorenz/forecasting/s6210/r0/preset=full/system.noise=0.01 | completed | t.S_short=14.46, t.S_long=35.22, t.R3=128.6, t.D3=137.2, t.P0=0.6752, t.AR=14.5, t.worker_total_s=331.5, t.harness_wall_s=335 |  |
| lorenz/forecasting/s6210/r0/preset=full/system.noise=0.05 | completed | t.S_short=13.67, t.S_long=29.1, t.R3=134.9, t.D3=140, t.P0=0.5635, t.AR=13.86, t.worker_total_s=332.9, t.harness_wall_s=336.4 |  |
| lorenz/forecasting/s6210/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=6.491, t.HT_long=33.02, t.R3=85.46, t.D3=5.957, t.P0=0.5448, t.AR=11.1, t.worker_total_s=142.7, t.harness_wall_s=146.1 |  |
| lorenz/forecasting/s6210/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.018, t.HT_long=31.9, t.R3=78.66, t.D3=4.948, t.P0=0.5552, t.AR=10.44, t.worker_total_s=132.6, t.harness_wall_s=136 |  |
| lorenz/forecasting/s6210/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=5.635, t.HT_long=33.94, t.R3=77.1, t.D3=5.779, t.P0=0.5483, t.AR=10.52, t.worker_total_s=133.6, t.harness_wall_s=137.1 |  |
| lorenz/forecasting/s6211/r0/preset=full/system.noise=0.0 | completed | t.S_short=14.84, t.S_long=39.39, t.R3=150, t.D3=118.8, t.P0=0.445, t.AR=14.25, t.worker_total_s=338.5, t.harness_wall_s=341.9 |  |
| lorenz/forecasting/s6211/r0/preset=full/system.noise=0.01 | completed | t.S_short=15.74, t.S_long=42.05, t.R3=261.3, t.D3=274.9, t.P0=0.6592, t.AR=14.45, t.worker_total_s=609.9, t.harness_wall_s=613.3 |  |
| lorenz/forecasting/s6211/r0/preset=full/system.noise=0.05 | completed | t.S_short=16.9, t.S_long=44.44, t.R3=214, t.D3=173.2, t.P0=0.6516, t.AR=13.76, t.worker_total_s=463.7, t.harness_wall_s=467.3 |  |
| lorenz/forecasting/s6211/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.612, t.HT_long=32.67, t.R3=90.31, t.D3=5.07, t.P0=0.578, t.AR=11.47, t.worker_total_s=145.8, t.harness_wall_s=149.3 |  |
| lorenz/forecasting/s6211/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.992, t.HT_long=38.25, t.R3=100.2, t.D3=5.49, t.P0=0.5443, t.AR=10.85, t.worker_total_s=162.4, t.harness_wall_s=165.7 |  |
| lorenz/forecasting/s6211/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.335, t.HT_long=35.81, t.R3=100.9, t.D3=5.799, t.P0=0.5435, t.AR=11.23, t.worker_total_s=160.7, t.harness_wall_s=164 |  |
| lorenz/forecasting/s6212/r0/preset=full/system.noise=0.0 | completed | t.S_short=14.98, t.S_long=40.11, t.R3=152.2, t.D3=118.7, t.P0=0.6542, t.AR=14.01, t.worker_total_s=341.4, t.harness_wall_s=344.9 |  |
| lorenz/forecasting/s6212/r0/preset=full/system.noise=0.01 | completed | t.S_short=15.97, t.S_long=42.22, t.R3=215.5, t.D3=179.6, t.P0=0.6413, t.AR=13.38, t.worker_total_s=468.2, t.harness_wall_s=472 |  |
| lorenz/forecasting/s6212/r0/preset=full/system.noise=0.05 | completed | t.S_short=17.42, t.S_long=43.49, t.R3=235.7, t.D3=175.3, t.P0=0.6545, t.AR=12.48, t.worker_total_s=485.9, t.harness_wall_s=489.8 |  |
| lorenz/forecasting/s6212/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.295, t.HT_long=32.23, t.R3=84.5, t.D3=5.375, t.P0=0.5394, t.AR=10.74, t.worker_total_s=138.8, t.harness_wall_s=142.1 |  |
| lorenz/forecasting/s6212/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.473, t.HT_long=34.54, t.R3=98.11, t.D3=5.457, t.P0=0.5099, t.AR=10.68, t.worker_total_s=155.9, t.harness_wall_s=159.3 |  |
| lorenz/forecasting/s6212/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.701, t.HT_long=33.71, t.R3=97.74, t.D3=5.096, t.P0=0.539, t.AR=10.48, t.worker_total_s=154.4, t.harness_wall_s=157.8 |  |
| lorenz/forecasting/s6213/r0/preset=full/system.noise=0.0 | completed | t.S_short=13.1, t.S_long=37.06, t.R3=128.6, t.D3=115.7, t.P0=0.6979, t.AR=15.42, t.worker_total_s=311.2, t.harness_wall_s=314.9 |  |
| lorenz/forecasting/s6213/r0/preset=full/system.noise=0.01 | completed | t.S_short=13.59, t.S_long=36.3, t.R3=205.6, t.D3=162.8, t.P0=0.6397, t.AR=13.88, t.worker_total_s=433.6, t.harness_wall_s=437.2 |  |
| lorenz/forecasting/s6213/r0/preset=full/system.noise=0.05 | completed | t.S_short=14.42, t.S_long=39.03, t.R3=198.3, t.D3=182.4, t.P0=0.6559, t.AR=14.45, t.worker_total_s=450, t.harness_wall_s=453.8 |  |
| lorenz/forecasting/s6213/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.451, t.HT_long=32.5, t.R3=89.05, t.D3=4.854, t.P0=0.6256, t.AR=11.13, t.worker_total_s=143.7, t.harness_wall_s=147 |  |
| lorenz/forecasting/s6213/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.903, t.HT_long=35.23, t.R3=96.48, t.D3=5.204, t.P0=0.5326, t.AR=10.63, t.worker_total_s=155.1, t.harness_wall_s=158.6 |  |
| lorenz/forecasting/s6213/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.585, t.HT_long=33.31, t.R3=97.18, t.D3=5.306, t.P0=0.5453, t.AR=11.15, t.worker_total_s=154.2, t.harness_wall_s=157.4 |  |
| lorenz/forecasting/s6214/r0/preset=full/system.noise=0.0 | completed | t.S_short=13.89, t.S_long=40.27, t.R3=146, t.D3=112.9, t.P0=0.6614, t.AR=13.62, t.worker_total_s=328.1, t.harness_wall_s=331.6 |  |
| lorenz/forecasting/s6214/r0/preset=full/system.noise=0.01 | completed | t.S_short=16.17, t.S_long=43.19, t.R3=267.3, t.D3=165.2, t.P0=0.4555, t.AR=9.544, t.worker_total_s=502.5, t.harness_wall_s=506 |  |
| lorenz/forecasting/s6214/r0/preset=full/system.noise=0.05 | completed | t.S_short=18.21, t.S_long=48.42, t.R3=230.1, t.D3=287.4, t.P0=0.7212, t.AR=15.21, t.worker_total_s=600.9, t.harness_wall_s=604.5 |  |
| lorenz/forecasting/s6214/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.328, t.HT_long=30.45, t.R3=84.83, t.D3=6.156, t.P0=0.5382, t.AR=10.92, t.worker_total_s=138.3, t.harness_wall_s=141.6 |  |
| lorenz/forecasting/s6214/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.987, t.HT_long=35.56, t.R3=99.49, t.D3=5.224, t.P0=0.5392, t.AR=10.31, t.worker_total_s=158.2, t.harness_wall_s=161.6 |  |
| lorenz/forecasting/s6214/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.038, t.HT_long=35.05, t.R3=99.25, t.D3=5.739, t.P0=0.5687, t.AR=11.19, t.worker_total_s=157.9, t.harness_wall_s=161.2 |  |
| lorenz/forecasting/s6215/r0/preset=full/system.noise=0.0 | completed | t.S_short=15.12, t.S_long=39.21, t.R3=159.8, t.D3=110.5, t.P0=0.4518, t.AR=13.97, t.worker_total_s=339.6, t.harness_wall_s=343.1 |  |
| lorenz/forecasting/s6215/r0/preset=full/system.noise=0.01 | completed | t.S_short=16.17, t.S_long=42.69, t.R3=258.7, t.D3=155.3, t.P0=0.4521, t.AR=9.639, t.worker_total_s=483.7, t.harness_wall_s=487.2 |  |
| lorenz/forecasting/s6215/r0/preset=full/system.noise=0.05 | completed | t.S_short=17.01, t.S_long=42.45, t.R3=251.2, t.D3=180.2, t.P0=0.681, t.AR=12.88, t.worker_total_s=505.1, t.harness_wall_s=508.9 |  |
| lorenz/forecasting/s6215/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.341, t.HT_long=31.15, t.R3=82.1, t.D3=5.457, t.P0=0.5308, t.AR=10.75, t.worker_total_s=135.4, t.harness_wall_s=138.6 |  |
| lorenz/forecasting/s6215/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.927, t.HT_long=36.83, t.R3=99.29, t.D3=5.356, t.P0=0.5388, t.AR=9.981, t.worker_total_s=159, t.harness_wall_s=162.9 |  |
| lorenz/forecasting/s6215/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.324, t.HT_long=35.79, t.R3=95.94, t.D3=5.427, t.P0=0.5406, t.AR=10.84, t.worker_total_s=154.9, t.harness_wall_s=158.7 |  |
| oscillator/forecasting/s6201/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=3.167, t.HT_long=5.497, t.R3=14.66, t.D3=1.29, t.P0=0.07612, t.AR=1.628, t.worker_total_s=26.33, t.harness_wall_s=30.14 |  |
| oscillator/forecasting/s6201/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=1.297, t.HT_long=4.287, t.R3=11.97, t.D3=1.279, t.P0=0.07118, t.AR=1.392, t.worker_total_s=20.33, t.harness_wall_s=21.38 |  |
| oscillator/forecasting/s6201/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.374, t.HT_long=2.422, t.R3=6.321, t.D3=0.6099, t.P0=0.03451, t.AR=0.7034, t.worker_total_s=11.48, t.harness_wall_s=12.4 |  |
| oscillator/forecasting/s6202/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=2.878, t.HT_long=4.936, t.R3=13.06, t.D3=1.276, t.P0=0.07163, t.AR=1.416, t.worker_total_s=23.67, t.harness_wall_s=25.18 |  |
| oscillator/forecasting/s6202/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=1.323, t.HT_long=2.237, t.R3=6.043, t.D3=1.12, t.P0=0.03354, t.AR=0.6784, t.worker_total_s=11.45, t.harness_wall_s=12.37 |  |
| oscillator/forecasting/s6202/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=2.916, t.HT_long=4.872, t.R3=12.92, t.D3=1.366, t.P0=0.08536, t.AR=1.462, t.worker_total_s=23.67, t.harness_wall_s=25.16 |  |
| oscillator/forecasting/s6203/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=2.84, t.HT_long=4.845, t.R3=12.68, t.D3=1.299, t.P0=0.07179, t.AR=1.412, t.worker_total_s=23.19, t.harness_wall_s=24.87 |  |
| oscillator/forecasting/s6203/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=1.386, t.HT_long=2.425, t.R3=7.507, t.D3=1.271, t.P0=0.07328, t.AR=1.491, t.worker_total_s=14.18, t.harness_wall_s=15.24 |  |
| oscillator/forecasting/s6203/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.381, t.HT_long=2.423, t.R3=6.291, t.D3=0.5975, t.P0=0.03395, t.AR=0.6839, t.worker_total_s=11.43, t.harness_wall_s=12.37 |  |
| oscillator/forecasting/s6204/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.444, t.HT_long=2.543, t.R3=6.653, t.D3=0.6395, t.P0=0.03897, t.AR=0.7268, t.worker_total_s=12.06, t.harness_wall_s=12.97 |  |
| oscillator/forecasting/s6204/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=1.289, t.HT_long=2.224, t.R3=6.047, t.D3=1.121, t.P0=0.03574, t.AR=0.7132, t.worker_total_s=11.44, t.harness_wall_s=12.43 |  |
| oscillator/forecasting/s6204/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.326, t.HT_long=2.275, t.R3=6.356, t.D3=0.9941, t.P0=0.03402, t.AR=0.7022, t.worker_total_s=11.7, t.harness_wall_s=13.09 |  |
| oscillator/forecasting/s6205/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.46, t.HT_long=2.521, t.R3=6.659, t.D3=0.6285, t.P0=0.0346, t.AR=0.7304, t.worker_total_s=12.05, t.harness_wall_s=13.08 |  |
| oscillator/forecasting/s6205/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=1.337, t.HT_long=2.227, t.R3=6.055, t.D3=1.13, t.P0=0.03354, t.AR=0.6962, t.worker_total_s=11.49, t.harness_wall_s=12.68 |  |
| oscillator/forecasting/s6205/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=2.934, t.HT_long=4.807, t.R3=12.98, t.D3=1.368, t.P0=0.07184, t.AR=1.394, t.worker_total_s=23.61, t.harness_wall_s=25.12 |  |
| oscillator/forecasting/s6206/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=2.946, t.HT_long=5.096, t.R3=13.45, t.D3=1.268, t.P0=0.07156, t.AR=1.462, t.worker_total_s=24.32, t.harness_wall_s=25.79 |  |
| oscillator/forecasting/s6206/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=2.712, t.HT_long=4.47, t.R3=6.592, t.D3=0.6054, t.P0=0.03652, t.AR=0.6812, t.worker_total_s=15.11, t.harness_wall_s=16.54 |  |
| oscillator/forecasting/s6206/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=2.942, t.HT_long=4.799, t.R3=13.39, t.D3=1.18, t.P0=0.07337, t.AR=1.5, t.worker_total_s=23.94, t.harness_wall_s=25.46 |  |
| oscillator/forecasting/s6207/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.475, t.HT_long=2.561, t.R3=6.648, t.D3=0.6363, t.P0=0.03654, t.AR=0.7376, t.worker_total_s=12.11, t.harness_wall_s=13.09 |  |
| oscillator/forecasting/s6207/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=2.797, t.HT_long=5.133, t.R3=13.31, t.D3=1.486, t.P0=0.04391, t.AR=0.8055, t.worker_total_s=23.59, t.harness_wall_s=25.05 |  |
| oscillator/forecasting/s6207/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.365, t.HT_long=2.429, t.R3=6.514, t.D3=1.075, t.P0=0.03938, t.AR=0.787, t.worker_total_s=12.22, t.harness_wall_s=13.15 |  |
| oscillator/forecasting/s6208/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.358, t.HT_long=2.41, t.R3=6.474, t.D3=0.6272, t.P0=0.03457, t.AR=0.6951, t.worker_total_s=11.61, t.harness_wall_s=12.56 |  |
| oscillator/forecasting/s6208/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=2.666, t.HT_long=4.612, t.R3=11.96, t.D3=2.274, t.P0=0.07056, t.AR=1.366, t.worker_total_s=22.98, t.harness_wall_s=24.43 |  |
| oscillator/forecasting/s6208/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.42, t.HT_long=2.521, t.R3=7.01, t.D3=1.019, t.P0=0.04069, t.AR=0.8299, t.worker_total_s=12.85, t.harness_wall_s=13.82 |  |
| oscillator/forecasting/s6209/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.371, t.HT_long=2.372, t.R3=6.341, t.D3=0.626, t.P0=0.0353, t.AR=0.6706, t.worker_total_s=11.43, t.harness_wall_s=12.4 |  |
| oscillator/forecasting/s6209/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=1.37, t.HT_long=2.336, t.R3=6.019, t.D3=0.5952, t.P0=0.03427, t.AR=0.7087, t.worker_total_s=11.08, t.harness_wall_s=12.41 |  |
| oscillator/forecasting/s6209/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=2.792, t.HT_long=4.846, t.R3=12.4, t.D3=1.925, t.P0=0.07116, t.AR=1.372, t.worker_total_s=23.44, t.harness_wall_s=24.98 |  |
| oscillator/forecasting/s6210/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=2.924, t.HT_long=5.049, t.R3=13.1, t.D3=1.272, t.P0=0.07077, t.AR=1.095, t.worker_total_s=23.54, t.harness_wall_s=24.99 |  |
| oscillator/forecasting/s6210/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=2.618, t.HT_long=4.454, t.R3=11.85, t.D3=2.256, t.P0=0.06909, t.AR=1.311, t.worker_total_s=22.6, t.harness_wall_s=24.14 |  |
| oscillator/forecasting/s6210/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=3.039, t.HT_long=5.11, t.R3=13.67, t.D3=2.224, t.P0=0.07282, t.AR=1.466, t.worker_total_s=25.62, t.harness_wall_s=27.18 |  |
| oscillator/forecasting/s6211/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.444, t.HT_long=2.507, t.R3=6.572, t.D3=0.6283, t.P0=0.03592, t.AR=0.7168, t.worker_total_s=11.92, t.harness_wall_s=12.93 |  |
| oscillator/forecasting/s6211/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=1.3, t.HT_long=2.27, t.R3=5.981, t.D3=0.605, t.P0=0.03442, t.AR=0.6959, t.worker_total_s=10.9, t.harness_wall_s=11.86 |  |
| oscillator/forecasting/s6211/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.324, t.HT_long=2.177, t.R3=6.234, t.D3=1.068, t.P0=0.03344, t.AR=0.672, t.worker_total_s=11.52, t.harness_wall_s=12.44 |  |
| oscillator/forecasting/s6212/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.501, t.HT_long=2.48, t.R3=6.382, t.D3=0.6102, t.P0=0.03369, t.AR=0.6803, t.worker_total_s=11.7, t.harness_wall_s=12.67 |  |
| oscillator/forecasting/s6212/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=1.338, t.HT_long=2.292, t.R3=6.83, t.D3=1.229, t.P0=0.07219, t.AR=1.395, t.worker_total_s=13.18, t.harness_wall_s=14.18 |  |
| oscillator/forecasting/s6212/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.408, t.HT_long=2.419, t.R3=6.384, t.D3=0.9298, t.P0=0.03546, t.AR=0.7132, t.worker_total_s=11.91, t.harness_wall_s=12.81 |  |
| oscillator/forecasting/s6213/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.478, t.HT_long=2.565, t.R3=6.537, t.D3=0.6068, t.P0=0.03528, t.AR=0.6913, t.worker_total_s=11.93, t.harness_wall_s=12.85 |  |
| oscillator/forecasting/s6213/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=2.857, t.HT_long=4.813, t.R3=11.69, t.D3=2.098, t.P0=0.05554, t.AR=1.263, t.worker_total_s=22.81, t.harness_wall_s=24.35 |  |
| oscillator/forecasting/s6213/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=2.837, t.HT_long=4.798, t.R3=11.82, t.D3=2.168, t.P0=0.03086, t.AR=0.6011, t.worker_total_s=22.29, t.harness_wall_s=23.72 |  |
| oscillator/forecasting/s6214/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=2.839, t.HT_long=4.812, t.R3=12.12, t.D3=1.184, t.P0=0.06659, t.AR=1.225, t.worker_total_s=22.29, t.harness_wall_s=23.81 |  |
| oscillator/forecasting/s6214/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=1.352, t.HT_long=2.292, t.R3=6.067, t.D3=1.056, t.P0=0.03496, t.AR=0.7044, t.worker_total_s=11.52, t.harness_wall_s=12.76 |  |
| oscillator/forecasting/s6214/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.438, t.HT_long=2.437, t.R3=6.491, t.D3=1.15, t.P0=0.03756, t.AR=0.7523, t.worker_total_s=12.32, t.harness_wall_s=13.33 |  |
| oscillator/forecasting/s6215/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.467, t.HT_long=2.515, t.R3=6.635, t.D3=0.6116, t.P0=0.03599, t.AR=0.7166, t.worker_total_s=12, t.harness_wall_s=12.97 |  |
| oscillator/forecasting/s6215/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=1.942, t.HT_long=2.27, t.R3=5.877, t.D3=0.5843, t.P0=0.03349, t.AR=0.6836, t.worker_total_s=11.4, t.harness_wall_s=12.8 |  |
| oscillator/forecasting/s6215/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.355, t.HT_long=2.377, t.R3=6.078, t.D3=1.056, t.P0=0.03489, t.AR=0.6992, t.worker_total_s=11.61, t.harness_wall_s=12.52 |  |
| rossler/forecasting/s6201/r0/preset=full/system.noise=0.0 | completed | t.S_short=14.44, t.S_long=41.77, t.worker_total_s=56.35, t.harness_wall_s=65.04 |  |
| rossler/forecasting/s6201/r0/preset=full/system.noise=0.01 | completed | t.S_short=15.8, t.S_long=45, t.worker_total_s=60.91, t.harness_wall_s=69.63 |  |
| rossler/forecasting/s6201/r0/preset=full/system.noise=0.05 | completed | t.S_short=18.44, t.S_long=49.96, t.worker_total_s=68.51, t.harness_wall_s=77.35 |  |
| rossler/forecasting/s6201/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.737, t.HT_long=30.15, t.R3=77.57, t.D3=6.423, t.P0=0.5617, t.AR=10.78, t.worker_total_s=131.3, t.harness_wall_s=145.9 |  |
| rossler/forecasting/s6201/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.383, t.HT_long=33.19, t.R3=96.12, t.D3=21.22, t.P0=0.5764, t.AR=10.72, t.worker_total_s=168.3, t.harness_wall_s=207 |  |
| rossler/forecasting/s6201/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.786, t.HT_long=36.6, t.R3=97.67, t.D3=5.916, t.P0=0.6072, t.AR=11.45, t.worker_total_s=159.1, t.harness_wall_s=201.9 |  |
| rossler/forecasting/s6202/r0/preset=full/system.noise=0.0 | completed | t.S_short=14.47, t.S_long=41.83, t.worker_total_s=56.39, t.harness_wall_s=99.18 |  |
| rossler/forecasting/s6202/r0/preset=full/system.noise=0.01 | completed | t.S_short=15.42, t.S_long=45.62, t.worker_total_s=61.15, t.harness_wall_s=99.36 |  |
| rossler/forecasting/s6202/r0/preset=full/system.noise=0.05 | completed | t.S_short=19.36, t.S_long=51.15, t.worker_total_s=70.63, t.harness_wall_s=107.4 |  |
| rossler/forecasting/s6202/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=6.045, t.HT_long=32.56, t.R3=90.58, t.D3=8.006, t.P0=0.5712, t.AR=11.33, t.worker_total_s=149.2, t.harness_wall_s=196.9 |  |
| rossler/forecasting/s6202/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.632, t.HT_long=37.1, t.R3=106.3, t.D3=5.983, t.P0=0.5449, t.AR=11.18, t.worker_total_s=167.8, t.harness_wall_s=218.2 |  |
| rossler/forecasting/s6202/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.698, t.HT_long=36.85, t.R3=101.1, t.D3=6.015, t.P0=0.6105, t.AR=11.19, t.worker_total_s=162.5, t.harness_wall_s=213.8 |  |
| rossler/forecasting/s6203/r0/preset=full/system.noise=0.0 | completed | t.S_short=15.61, t.S_long=43.16, t.worker_total_s=58.88, t.harness_wall_s=109.4 |  |
| rossler/forecasting/s6203/r0/preset=full/system.noise=0.01 | completed | t.S_short=17.16, t.S_long=45.9, t.worker_total_s=63.17, t.harness_wall_s=108 |  |
| rossler/forecasting/s6203/r0/preset=full/system.noise=0.05 | completed | t.S_short=19, t.S_long=40.49, t.worker_total_s=59.57, t.harness_wall_s=84.6 |  |
| rossler/forecasting/s6203/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=5.675, t.HT_long=32.33, t.R3=86.3, t.D3=6.444, t.P0=0.5575, t.AR=11, t.worker_total_s=142.4, t.harness_wall_s=159.8 |  |
| rossler/forecasting/s6203/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=7.135, t.HT_long=37.28, t.R3=106.7, t.D3=21.07, t.P0=0.544, t.AR=11.46, t.worker_total_s=184.3, t.harness_wall_s=199.1 |  |
| rossler/forecasting/s6203/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.424, t.HT_long=34.42, t.R3=73.62, t.D3=13.91, t.P0=0.3654, t.AR=6.85, t.worker_total_s=135.6, t.harness_wall_s=159.4 |  |
| rossler/forecasting/s6204/r0/preset=full/system.noise=0.0 | completed | t.S_short=15.77, t.S_long=46.21, t.worker_total_s=62.12, t.harness_wall_s=82.78 |  |
| rossler/forecasting/s6204/r0/preset=full/system.noise=0.01 | completed | t.S_short=17.41, t.S_long=48.41, t.worker_total_s=65.93, t.harness_wall_s=80.66 |  |
| rossler/forecasting/s6204/r0/preset=full/system.noise=0.05 | completed | t.S_short=20.56, t.S_long=53.32, t.worker_total_s=73.99, t.harness_wall_s=95.19 |  |
| rossler/forecasting/s6204/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=4.936, t.HT_long=26.07, t.R3=56.47, t.D3=4.974, t.P0=0.408, t.AR=4.61, t.worker_total_s=97.52, t.harness_wall_s=115.9 |  |
| rossler/forecasting/s6204/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=7.157, t.HT_long=38.27, t.R3=98.58, t.D3=5.603, t.P0=0.5413, t.AR=11.1, t.worker_total_s=161.4, t.harness_wall_s=198.4 |  |
| rossler/forecasting/s6204/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.989, t.HT_long=38.84, t.R3=97.84, t.D3=3.69, t.P0=0.3785, t.AR=7.606, t.worker_total_s=155.4, t.harness_wall_s=195 |  |
| rossler/forecasting/s6205/r0/preset=full/system.noise=0.0 | completed | t.S_short=10.45, t.S_long=28.31, t.worker_total_s=38.82, t.harness_wall_s=77.32 |  |
| rossler/forecasting/s6205/r0/preset=full/system.noise=0.01 | completed | t.S_short=17.07, t.S_long=46.52, t.worker_total_s=63.7, t.harness_wall_s=84.96 |  |
| rossler/forecasting/s6205/r0/preset=full/system.noise=0.05 | completed | t.S_short=19.36, t.S_long=50.11, t.worker_total_s=69.55, t.harness_wall_s=82.13 |  |
| rossler/forecasting/s6205/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=6.124, t.HT_long=32.85, t.R3=89.01, t.D3=5.52, t.P0=0.587, t.AR=11.46, t.worker_total_s=145.7, t.harness_wall_s=154.6 |  |
| rossler/forecasting/s6205/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.737, t.HT_long=36.57, t.R3=72.7, t.D3=13.87, t.P0=0.3754, t.AR=7.535, t.worker_total_s=137.9, t.harness_wall_s=147.5 |  |
| rossler/forecasting/s6205/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=6.949, t.HT_long=38.57, t.R3=104.2, t.D3=5.468, t.P0=0.5463, t.AR=11.48, t.worker_total_s=167.3, t.harness_wall_s=221.3 |  |
| rossler/forecasting/s6206/r0/preset=full/system.noise=0.0 | completed | t.S_short=15.33, t.S_long=41.19, t.worker_total_s=56.67, t.harness_wall_s=110.3 |  |
| rossler/forecasting/s6206/r0/preset=full/system.noise=0.01 | completed | t.S_short=13.89, t.S_long=45.47, t.worker_total_s=59.5, t.harness_wall_s=118.3 |  |
| rossler/forecasting/s6206/r0/preset=full/system.noise=0.05 | completed | t.S_short=12.77, t.S_long=34.22, t.worker_total_s=47.06, t.harness_wall_s=123.7 |  |
| rossler/forecasting/s6206/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=4.1, t.HT_long=22.78, t.R3=58.57, t.D3=3.712, t.P0=0.3823, t.AR=7.705, t.worker_total_s=97.3, t.harness_wall_s=194.3 |  |
| rossler/forecasting/s6206/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=4.763, t.HT_long=25.61, t.R3=68.99, t.D3=13.51, t.P0=0.3752, t.AR=7.327, t.worker_total_s=120.6, t.harness_wall_s=222 |  |
| rossler/forecasting/s6206/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=4.416, t.HT_long=24.69, t.R3=64.56, t.D3=3.832, t.P0=0.3629, t.AR=7.392, t.worker_total_s=105.3, t.harness_wall_s=208.2 |  |
| rossler/forecasting/s6207/r0/preset=full/system.noise=0.0 | completed | t.S_short=10.08, t.S_long=25.35, t.worker_total_s=35.5, t.harness_wall_s=137.1 |  |
| rossler/forecasting/s6207/r0/preset=full/system.noise=0.01 | completed | t.S_short=16.68, t.S_long=46.45, t.worker_total_s=63.24, t.harness_wall_s=162.7 |  |
| rossler/forecasting/s6207/r0/preset=full/system.noise=0.05 | completed | t.S_short=12.92, t.S_long=33.83, t.worker_total_s=46.83, t.harness_wall_s=152.4 |  |
| rossler/forecasting/s6207/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=3.98, t.HT_long=22.12, t.R3=57.5, t.D3=3.622, t.P0=0.3567, t.AR=7.174, t.worker_total_s=94.81, t.harness_wall_s=202 |  |
| rossler/forecasting/s6207/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=6.37, t.HT_long=35.72, t.R3=90.99, t.D3=5.657, t.P0=0.5326, t.AR=10.33, t.worker_total_s=149.7, t.harness_wall_s=262.9 |  |
| rossler/forecasting/s6207/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=4.304, t.HT_long=23.62, t.R3=63.61, t.D3=3.518, t.P0=0.3577, t.AR=7.091, t.worker_total_s=102.6, t.harness_wall_s=212.8 |  |
| rossler/forecasting/s6208/r0/preset=full/system.noise=0.0 | completed | t.S_short=14.83, t.S_long=39.65, t.worker_total_s=54.59, t.harness_wall_s=173.9 |  |
| rossler/forecasting/s6208/r0/preset=full/system.noise=0.01 | completed | t.S_short=10.9, t.S_long=29.77, t.worker_total_s=40.75, t.harness_wall_s=156 |  |
| rossler/forecasting/s6208/r0/preset=full/system.noise=0.05 | completed | t.S_short=12.41, t.S_long=30.88, t.worker_total_s=43.37, t.harness_wall_s=157.4 |  |
| rossler/forecasting/s6208/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=3.613, t.HT_long=20.74, t.R3=51.24, t.D3=3.97, t.P0=0.3414, t.AR=7.026, t.worker_total_s=86.99, t.harness_wall_s=200.1 |  |
| rossler/forecasting/s6208/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=4.397, t.HT_long=20.77, t.R3=63.95, t.D3=13.36, t.P0=0.3414, t.AR=7.078, t.worker_total_s=109.9, t.harness_wall_s=219.5 |  |
| rossler/forecasting/s6208/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=4.094, t.HT_long=24.44, t.R3=64.09, t.D3=3.672, t.P0=0.3596, t.AR=7.218, t.worker_total_s=103.9, t.harness_wall_s=218.8 |  |
| rossler/forecasting/s6209/r0/preset=full/system.noise=0.0 | completed | t.S_short=9.935, t.S_long=27.64, t.worker_total_s=37.66, t.harness_wall_s=144 |  |
| rossler/forecasting/s6209/r0/preset=full/system.noise=0.01 | completed | t.S_short=16.58, t.S_long=44.86, t.worker_total_s=61.55, t.harness_wall_s=168.9 |  |
| rossler/forecasting/s6209/r0/preset=full/system.noise=0.05 | completed | t.S_short=12.23, t.S_long=30.62, t.worker_total_s=42.92, t.harness_wall_s=153 |  |
| rossler/forecasting/s6209/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=3.74, t.HT_long=21.41, t.R3=50.54, t.D3=11.75, t.P0=0.3473, t.AR=7.225, t.worker_total_s=95.08, t.harness_wall_s=194.3 |  |
| rossler/forecasting/s6209/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=4.595, t.HT_long=22.2, t.R3=66.68, t.D3=13.02, t.P0=0.3563, t.AR=7.321, t.worker_total_s=114.2, t.harness_wall_s=220.8 |  |
| rossler/forecasting/s6209/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=4.096, t.HT_long=24.21, t.R3=64.5, t.D3=3.494, t.P0=0.3608, t.AR=7.315, t.worker_total_s=104.1, t.harness_wall_s=206.3 |  |
| rossler/forecasting/s6210/r0/preset=full/system.noise=0.0 | completed | t.S_short=9.842, t.S_long=27.81, t.worker_total_s=37.71, t.harness_wall_s=136.2 |  |
| rossler/forecasting/s6210/r0/preset=full/system.noise=0.01 | completed | t.S_short=10.95, t.S_long=29.62, t.worker_total_s=40.64, t.harness_wall_s=150.5 |  |
| rossler/forecasting/s6210/r0/preset=full/system.noise=0.05 | completed | t.S_short=11.37, t.S_long=32.29, t.worker_total_s=43.73, t.harness_wall_s=156.4 |  |
| rossler/forecasting/s6210/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=3.729, t.HT_long=21.16, t.R3=53.76, t.D3=3.622, t.P0=0.3291, t.AR=3.855, t.worker_total_s=86.51, t.harness_wall_s=203.1 |  |
| rossler/forecasting/s6210/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=4.503, t.HT_long=23.09, t.R3=50.13, t.D3=5.449, t.P0=0.1429, t.AR=2.898, t.worker_total_s=86.27, t.harness_wall_s=200.4 |  |
| rossler/forecasting/s6210/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=4.018, t.HT_long=24.05, t.R3=53.8, t.D3=2.607, t.P0=0.2755, t.AR=5.295, t.worker_total_s=90.12, t.harness_wall_s=212.5 |  |
| rossler/forecasting/s6211/r0/preset=full/system.noise=0.0 | completed | t.S_short=9.766, t.S_long=26.69, t.worker_total_s=36.54, t.harness_wall_s=156.3 |  |
| rossler/forecasting/s6211/r0/preset=full/system.noise=0.01 | completed | t.S_short=10.32, t.S_long=22.93, t.worker_total_s=33.28, t.harness_wall_s=166 |  |
| rossler/forecasting/s6211/r0/preset=full/system.noise=0.05 | completed | t.S_short=11.88, t.S_long=27.96, t.worker_total_s=39.91, t.harness_wall_s=168 |  |
| rossler/forecasting/s6211/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=3.478, t.HT_long=19.04, t.R3=42.64, t.D3=3.296, t.P0=0.2978, t.AR=5.525, t.worker_total_s=74.33, t.harness_wall_s=201.6 |  |
| rossler/forecasting/s6211/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=3.704, t.HT_long=19.07, t.R3=48.75, t.D3=2.667, t.P0=0.2846, t.AR=5.305, t.worker_total_s=79.84, t.harness_wall_s=213.3 |  |
| rossler/forecasting/s6211/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=3.264, t.HT_long=13.87, t.R3=23.45, t.D3=1.32, t.P0=0.1376, t.AR=2.628, t.worker_total_s=44.7, t.harness_wall_s=179.2 |  |
| rossler/forecasting/s6212/r0/preset=full/system.noise=0.0 | completed | t.S_short=3.942, t.S_long=9.97, t.worker_total_s=13.94, t.harness_wall_s=141.9 |  |
| rossler/forecasting/s6212/r0/preset=full/system.noise=0.01 | completed | t.S_short=3.749, t.S_long=10.81, t.worker_total_s=14.58, t.harness_wall_s=143.7 |  |
| rossler/forecasting/s6212/r0/preset=full/system.noise=0.05 | completed | t.S_short=4.574, t.S_long=11.89, t.worker_total_s=16.49, t.harness_wall_s=151.5 |  |
| rossler/forecasting/s6212/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.374, t.HT_long=8.161, t.R3=37.72, t.D3=3.342, t.P0=0.2847, t.AR=5.399, t.worker_total_s=56.32, t.harness_wall_s=180.3 |  |
| rossler/forecasting/s6212/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=3.455, t.HT_long=18.31, t.R3=47.29, t.D3=2.695, t.P0=0.2899, t.AR=5.474, t.worker_total_s=77.57, t.harness_wall_s=215.6 |  |
| rossler/forecasting/s6212/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.852, t.HT_long=8.713, t.R3=22.7, t.D3=1.034, t.P0=0.1301, t.AR=2.445, t.worker_total_s=36.91, t.harness_wall_s=170.3 |  |
| rossler/forecasting/s6213/r0/preset=full/system.noise=0.0 | completed | t.S_short=4.068, t.S_long=10.39, t.worker_total_s=14.49, t.harness_wall_s=145.5 |  |
| rossler/forecasting/s6213/r0/preset=full/system.noise=0.01 | completed | t.S_short=3.902, t.S_long=10.87, t.worker_total_s=14.8, t.harness_wall_s=156.3 |  |
| rossler/forecasting/s6213/r0/preset=full/system.noise=0.05 | completed | t.S_short=4.408, t.S_long=12.02, t.worker_total_s=16.46, t.harness_wall_s=167.8 |  |
| rossler/forecasting/s6213/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.318, t.HT_long=7.603, t.R3=36.45, t.D3=9.337, t.P0=0.291, t.AR=5.692, t.worker_total_s=60.72, t.harness_wall_s=218.9 |  |
| rossler/forecasting/s6213/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=1.716, t.HT_long=8.542, t.R3=23.17, t.D3=5.143, t.P0=0.1431, t.AR=2.675, t.worker_total_s=41.41, t.harness_wall_s=209.3 |  |
| rossler/forecasting/s6213/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=2.633, t.HT_long=9.222, t.R3=24.17, t.D3=1.376, t.P0=0.1452, t.AR=2.925, t.worker_total_s=40.51, t.harness_wall_s=192 |  |
| rossler/forecasting/s6214/r0/preset=full/system.noise=0.0 | completed | t.S_short=3.523, t.S_long=10.25, t.worker_total_s=13.8, t.harness_wall_s=183.2 |  |
| rossler/forecasting/s6214/r0/preset=full/system.noise=0.01 | completed | t.S_short=8.077, t.S_long=18.43, t.worker_total_s=26.53, t.harness_wall_s=187 |  |
| rossler/forecasting/s6214/r0/preset=full/system.noise=0.05 | completed | t.S_short=4.876, t.S_long=12.26, t.worker_total_s=17.17, t.harness_wall_s=178.9 |  |
| rossler/forecasting/s6214/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.476, t.HT_long=8.284, t.R3=21.55, t.D3=1.256, t.P0=0.1461, t.AR=2.919, t.worker_total_s=35.66, t.harness_wall_s=196.3 |  |
| rossler/forecasting/s6214/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=2.644, t.HT_long=8.79, t.R3=24.69, t.D3=1.493, t.P0=0.1477, t.AR=3.031, t.worker_total_s=40.83, t.harness_wall_s=197.4 |  |
| rossler/forecasting/s6214/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.509, t.HT_long=8.915, t.R3=49.35, t.D3=2.965, t.P0=0.3046, t.AR=6.396, t.worker_total_s=69.48, t.harness_wall_s=217.8 |  |
| rossler/forecasting/s6215/r0/preset=full/system.noise=0.0 | completed | t.S_short=7.697, t.S_long=22.15, t.worker_total_s=29.93, t.harness_wall_s=180.5 |  |
| rossler/forecasting/s6215/r0/preset=full/system.noise=0.01 | completed | t.S_short=3.958, t.S_long=12.57, t.worker_total_s=16.6, t.harness_wall_s=161.4 |  |
| rossler/forecasting/s6215/r0/preset=full/system.noise=0.05 | completed | t.S_short=5.17, t.S_long=23.99, t.worker_total_s=29.22, t.harness_wall_s=172.9 |  |
| rossler/forecasting/s6215/r0/preset=partial/system.noise=0.0 | completed | t.HT_short=1.67, t.HT_long=9.896, t.R3=24.58, t.D3=5.808, t.P0=0.1732, t.AR=3.558, t.worker_total_s=45.71, t.harness_wall_s=181.9 |  |
| rossler/forecasting/s6215/r0/preset=partial/system.noise=0.01 | completed | t.HT_short=3.879, t.HT_long=10.21, t.R3=29.76, t.D3=5.859, t.P0=0.1475, t.AR=2.99, t.worker_total_s=52.87, t.harness_wall_s=168.6 |  |
| rossler/forecasting/s6215/r0/preset=partial/system.noise=0.05 | completed | t.HT_short=1.9, t.HT_long=10.36, t.R3=30.22, t.D3=1.697, t.P0=0.1837, t.AR=3.535, t.worker_total_s=47.93, t.harness_wall_s=150.4 |  |
| van_der_pol/forecasting/s6201/r0/preset=full/system.noise=0.0 | completed | t.S_short=2.296, t.S_long=9.062, t.worker_total_s=11.36, t.harness_wall_s=54.27 |  |
| van_der_pol/forecasting/s6201/r0/preset=full/system.noise=0.01 | completed | t.S_short=2.457, t.S_long=11.08, t.worker_total_s=13.54, t.harness_wall_s=49.97 |  |
| van_der_pol/forecasting/s6201/r0/preset=full/system.noise=0.05 | completed | t.S_short=5.273, t.S_long=22.89, t.worker_total_s=28.17, t.harness_wall_s=65.96 |  |
| van_der_pol/forecasting/s6202/r0/preset=full/system.noise=0.0 | completed | t.S_short=2.495, t.S_long=11.4, t.worker_total_s=13.9, t.harness_wall_s=47.21 |  |
| van_der_pol/forecasting/s6202/r0/preset=full/system.noise=0.01 | completed | t.S_short=2.536, t.S_long=11.5, t.worker_total_s=14.04, t.harness_wall_s=46.78 |  |
| van_der_pol/forecasting/s6202/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.754, t.S_long=11.29, t.worker_total_s=14.05, t.harness_wall_s=45.18 |  |
| van_der_pol/forecasting/s6203/r0/preset=full/system.noise=0.0 | completed | t.S_short=2.81, t.S_long=11.37, t.worker_total_s=14.19, t.harness_wall_s=43.75 |  |
| van_der_pol/forecasting/s6203/r0/preset=full/system.noise=0.01 | completed | t.S_short=2.791, t.S_long=11.3, t.worker_total_s=14.1, t.harness_wall_s=41.91 |  |
| van_der_pol/forecasting/s6203/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.756, t.S_long=10.43, t.worker_total_s=13.19, t.harness_wall_s=28.41 |  |
| van_der_pol/forecasting/s6204/r0/preset=full/system.noise=0.0 | completed | t.S_short=2.459, t.S_long=10.48, t.worker_total_s=12.95, t.harness_wall_s=27.03 |  |
| van_der_pol/forecasting/s6204/r0/preset=full/system.noise=0.01 | completed | t.S_short=5.193, t.S_long=23.71, t.worker_total_s=28.91, t.harness_wall_s=43.95 |  |
| van_der_pol/forecasting/s6204/r0/preset=full/system.noise=0.05 | completed | t.S_short=5.173, t.S_long=23.81, t.worker_total_s=29, t.harness_wall_s=44.25 |  |
| van_der_pol/forecasting/s6205/r0/preset=full/system.noise=0.0 | completed | t.S_short=2.534, t.S_long=22.53, t.worker_total_s=25.08, t.harness_wall_s=40.26 |  |
| van_der_pol/forecasting/s6205/r0/preset=full/system.noise=0.01 | completed | t.S_short=5.609, t.S_long=23.92, t.worker_total_s=29.54, t.harness_wall_s=47.23 |  |
| van_der_pol/forecasting/s6205/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.728, t.S_long=11.64, t.worker_total_s=14.37, t.harness_wall_s=33.09 |  |
| van_der_pol/forecasting/s6206/r0/preset=full/system.noise=0.0 | completed | t.S_short=5.794, t.S_long=23.1, t.worker_total_s=28.9, t.harness_wall_s=46.3 |  |
| van_der_pol/forecasting/s6206/r0/preset=full/system.noise=0.01 | completed | t.S_short=2.784, t.S_long=11.6, t.worker_total_s=14.39, t.harness_wall_s=31.37 |  |
| van_der_pol/forecasting/s6206/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.827, t.S_long=11.73, t.worker_total_s=14.56, t.harness_wall_s=30.37 |  |
| van_der_pol/forecasting/s6207/r0/preset=full/system.noise=0.0 | completed | t.S_short=2.819, t.S_long=11.77, t.worker_total_s=14.6, t.harness_wall_s=30.15 |  |
| van_der_pol/forecasting/s6207/r0/preset=full/system.noise=0.01 | completed | t.S_short=5.98, t.S_long=22.5, t.worker_total_s=28.5, t.harness_wall_s=43.72 |  |
| van_der_pol/forecasting/s6207/r0/preset=full/system.noise=0.05 | completed | t.S_short=6.006, t.S_long=13.54, t.worker_total_s=19.57, t.harness_wall_s=34.28 |  |
| van_der_pol/forecasting/s6208/r0/preset=full/system.noise=0.0 | completed | t.S_short=2.888, t.S_long=11.81, t.worker_total_s=14.7, t.harness_wall_s=23.31 |  |
| van_der_pol/forecasting/s6208/r0/preset=full/system.noise=0.01 | completed | t.S_short=5.916, t.S_long=19.17, t.worker_total_s=25.1, t.harness_wall_s=33.39 |  |
| van_der_pol/forecasting/s6208/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.931, t.S_long=10.48, t.worker_total_s=13.42, t.harness_wall_s=18.8 |  |
| van_der_pol/forecasting/s6209/r0/preset=full/system.noise=0.0 | completed | t.S_short=4.93, t.S_long=21.04, t.worker_total_s=25.99, t.harness_wall_s=38.49 |  |
| van_der_pol/forecasting/s6209/r0/preset=full/system.noise=0.01 | completed | t.S_short=2.508, t.S_long=10.16, t.worker_total_s=12.67, t.harness_wall_s=32.71 |  |
| van_der_pol/forecasting/s6209/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.54, t.S_long=10.34, t.worker_total_s=12.89, t.harness_wall_s=33.95 |  |
| van_der_pol/forecasting/s6210/r0/preset=full/system.noise=0.0 | completed | t.S_short=5.06, t.S_long=20.46, t.worker_total_s=25.53, t.harness_wall_s=47.65 |  |
| van_der_pol/forecasting/s6210/r0/preset=full/system.noise=0.01 | completed | t.S_short=2.5, t.S_long=10.26, t.worker_total_s=12.77, t.harness_wall_s=36.81 |  |
| van_der_pol/forecasting/s6210/r0/preset=full/system.noise=0.05 | completed | t.S_short=5.146, t.S_long=20.75, t.worker_total_s=25.9, t.harness_wall_s=50.02 |  |
| van_der_pol/forecasting/s6211/r0/preset=full/system.noise=0.0 | completed | t.S_short=4.847, t.S_long=21.54, t.worker_total_s=26.4, t.harness_wall_s=52.17 |  |
| van_der_pol/forecasting/s6211/r0/preset=full/system.noise=0.01 | completed | t.S_short=2.531, t.S_long=22.56, t.worker_total_s=25.1, t.harness_wall_s=53.02 |  |
| van_der_pol/forecasting/s6211/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.588, t.S_long=20.34, t.worker_total_s=22.93, t.harness_wall_s=51.5 |  |
| van_der_pol/forecasting/s6212/r0/preset=full/system.noise=0.0 | completed | t.S_short=5.094, t.S_long=14.61, t.worker_total_s=19.72, t.harness_wall_s=44.57 |  |
| van_der_pol/forecasting/s6212/r0/preset=full/system.noise=0.01 | completed | t.S_short=2.612, t.S_long=11.13, t.worker_total_s=13.75, t.harness_wall_s=44.16 |  |
| van_der_pol/forecasting/s6212/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.584, t.S_long=11.51, t.worker_total_s=14.1, t.harness_wall_s=39.91 |  |
| van_der_pol/forecasting/s6213/r0/preset=full/system.noise=0.0 | completed | t.S_short=5.299, t.S_long=16.11, t.worker_total_s=21.41, t.harness_wall_s=51.25 |  |
| van_der_pol/forecasting/s6213/r0/preset=full/system.noise=0.01 | completed | t.S_short=5.422, t.S_long=24.35, t.worker_total_s=29.78, t.harness_wall_s=56.9 |  |
| van_der_pol/forecasting/s6213/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.751, t.S_long=12.34, t.worker_total_s=15.1, t.harness_wall_s=42.08 |  |
| van_der_pol/forecasting/s6214/r0/preset=full/system.noise=0.0 | completed | t.S_short=5.229, t.S_long=24.2, t.worker_total_s=29.45, t.harness_wall_s=52.66 |  |
| van_der_pol/forecasting/s6214/r0/preset=full/system.noise=0.01 | completed | t.S_short=4.669, t.S_long=24.92, t.worker_total_s=29.59, t.harness_wall_s=48.9 |  |
| van_der_pol/forecasting/s6214/r0/preset=full/system.noise=0.05 | completed | t.S_short=2.888, t.S_long=12.06, t.worker_total_s=14.96, t.harness_wall_s=32.45 |  |
| van_der_pol/forecasting/s6215/r0/preset=full/system.noise=0.0 | completed | t.S_short=2.797, t.S_long=11.85, t.worker_total_s=14.66, t.harness_wall_s=30.43 |  |
| van_der_pol/forecasting/s6215/r0/preset=full/system.noise=0.01 | completed | t.S_short=2.841, t.S_long=11.94, t.worker_total_s=14.79, t.harness_wall_s=27.7 |  |
| van_der_pol/forecasting/s6215/r0/preset=full/system.noise=0.05 | completed | t.S_short=5.714, t.S_long=23.88, t.worker_total_s=29.6, t.harness_wall_s=37.57 |  |
