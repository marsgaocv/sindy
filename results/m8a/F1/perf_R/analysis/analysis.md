# perf_R: randomized multi-arm timing

Blocks 30; interfered blocks [21, 24, 27]; median run frequency 2321892.6 kHz.

## vs M7: primary (all blocks)

| case | arm | n | geomean | 95% CI | p_holm | verdict | orig. rule |
|---|---|---|---|---|---|---|---|
| pde_grid_X128 | A4 | 30 | 0.953 | 0.905–1.006 | 0.0853 | no_detectable_change |  |
| sweep_length_T4000 | A4 | 30 | 0.999 | 0.929–1.072 | 0.73 | no_detectable_change |  |
| pde_grid_X128 | A5 | 30 | 0.937 | 0.894–0.984 | 0.0269 | faster |  |
| sweep_length_T4000 | A5 | 30 | 0.921 | 0.853–0.992 | 0.059 | faster |  |
| pde_grid_X128 | F1 | 30 | 0.941 | 0.900–0.984 | 0.0284 | faster |  |
| sweep_length_T4000 | F1 | 30 | 0.909 | 0.851–0.972 | 0.00438 | faster |  |

## vs M7: sensitivity (27 clean blocks)

| case | arm | n | geomean | 95% CI | p_holm | verdict | orig. rule |
|---|---|---|---|---|---|---|---|
| pde_grid_X128 | A4 | 27 | 0.948 | 0.899–1.003 | 0.0771 | no_detectable_change |  |
| sweep_length_T4000 | A4 | 27 | 1.013 | 0.941–1.092 | 0.611 | no_detectable_change |  |
| pde_grid_X128 | A5 | 27 | 0.939 | 0.893–0.991 | 0.0483 | faster |  |
| sweep_length_T4000 | A5 | 27 | 0.922 | 0.857–0.994 | 0.0486 | faster |  |
| pde_grid_X128 | F1 | 27 | 0.932 | 0.892–0.975 | 0.0101 | faster |  |
| sweep_length_T4000 | F1 | 27 | 0.921 | 0.859–0.988 | 0.0148 | faster |  |

## process modes

| case | threshold s | slow runs per arm | Fisher p vs ref |
|---|---|---|---|
| pde_grid_X128 | 0.0155 | {'A4': '6/30', 'A5': '5/30', 'F1': '4/30', 'M7': '11/30'} | A4 0.252, A5 0.143, F1 0.0716 |
| sweep_length_T4000 | 0.0052 | {'A4': '4/30', 'A5': '5/30', 'F1': '3/30', 'M7': '4/30'} | A4 1, A5 1, F1 1 |
