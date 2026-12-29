# perf_Q: randomized multi-arm timing

Blocks 30; interfered blocks none; median run frequency 2335401.9 kHz.

## vs M7: primary (all blocks)

| case | arm | n | geomean | 95% CI | p_holm | verdict | orig. rule |
|---|---|---|---|---|---|---|---|
| pde_grid_X128 | A4 | 30 | 0.988 | 0.951–1.025 | 1 | no_detectable_change |  |
| sweep_length_T4000 | A4 | 30 | 0.960 | 0.882–1.044 | 1 | no_detectable_change |  |
| pde_grid_X128 | A5 | 30 | 0.984 | 0.939–1.030 | 0.404 | no_detectable_change |  |
| sweep_length_T4000 | A5 | 30 | 0.851 | 0.798–0.901 | 8.52e-06 | faster |  |
| pde_grid_X128 | F1 | 30 | 0.965 | 0.925–1.006 | 0.0482 | no_detectable_change |  |
| sweep_length_T4000 | F1 | 30 | 0.880 | 0.809–0.959 | 0.0067 | faster |  |

## vs M7: sensitivity (30 clean blocks)

| case | arm | n | geomean | 95% CI | p_holm | verdict | orig. rule |
|---|---|---|---|---|---|---|---|
| pde_grid_X128 | A4 | 30 | 0.988 | 0.951–1.025 | 1 | no_detectable_change |  |
| sweep_length_T4000 | A4 | 30 | 0.960 | 0.882–1.044 | 1 | no_detectable_change |  |
| pde_grid_X128 | A5 | 30 | 0.984 | 0.939–1.030 | 0.404 | no_detectable_change |  |
| sweep_length_T4000 | A5 | 30 | 0.851 | 0.798–0.901 | 8.52e-06 | faster |  |
| pde_grid_X128 | F1 | 30 | 0.965 | 0.925–1.006 | 0.0482 | no_detectable_change |  |
| sweep_length_T4000 | F1 | 30 | 0.880 | 0.809–0.959 | 0.0067 | faster |  |

## process modes

| case | threshold s | slow runs per arm | Fisher p vs ref |
|---|---|---|---|
| pde_grid_X128 | 0.0154 | {'A4': '5/30', 'A5': '8/30', 'F1': '5/30', 'M7': '7/30'} | A4 0.748, A5 1, F1 0.748 |
| sweep_length_T4000 | 0.0052 | {'A4': '4/30', 'A5': '2/30', 'F1': '4/30', 'M7': '8/30'} | A4 0.333, A5 0.0797, F1 0.333 |
