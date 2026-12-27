# Differential `R20261226-163659-m1-reference-baseline-v1-reference-5465` vs `R20261226-163418-m1-reference-baseline-v1-reference-ea73`

rtol=1e-06 atol=1e-09; counts {'support_mismatch': 4, 'agree': 8}

| case | class | max abs coef diff | deriv | forecast | support diff |
|---|---|---|---|---|---|
| burgers_small/discovery/s11/r0/system.noise=0.0 | support_mismatch | 1.001 | 1.9997550820876737 |  | (0, ('pde', 0, 1)), (0, ('pde', 0, 2)), (0, ('pde', 1, 1)) |
| burgers_small/discovery/s11/r0/system.noise=0.01 | support_mismatch | 0.8444 | 1.9996931634221444 |  | (0, ('pde', 1, 0)), (0, ('pde', 1, 1)), (0, ('pde', 2, 0)), (0, ('pde', 2, 1)) |
| burgers_small/discovery/s29/r0/system.noise=0.0 | support_mismatch | 1.001 | 1.9998430516159884 |  | (0, ('pde', 0, 1)), (0, ('pde', 0, 2)), (0, ('pde', 1, 1)) |
| burgers_small/discovery/s29/r0/system.noise=0.01 | support_mismatch | 0.8411 | 1.9998861950688411 |  | (0, ('pde', 1, 0)), (0, ('pde', 1, 1)), (0, ('pde', 2, 0)), (0, ('pde', 2, 1)) |
| lorenz/discovery/s11/r0/system.noise=0.0 | agree | 0 | 0.0 | 0.0 |  |
| lorenz/discovery/s11/r0/system.noise=0.01 | agree | 0 | 0.0 | 0.0 |  |
| lorenz/discovery/s29/r0/system.noise=0.0 | agree | 0 | 0.0 | 0.0 |  |
| lorenz/discovery/s29/r0/system.noise=0.01 | agree | 0 | 0.0 | 0.0 |  |
| oscillator/discovery/s11/r0/system.noise=0.0 | agree | 0 | 0.0 | 0.0 |  |
| oscillator/discovery/s11/r0/system.noise=0.01 | agree | 0 | 0.0 | 0.0 |  |
| oscillator/discovery/s29/r0/system.noise=0.0 | agree | 0 | 0.0 | 0.0 |  |
| oscillator/discovery/s29/r0/system.noise=0.01 | agree | 0 | 0.0 | 0.0 |  |
