# Differential `R20261226-163659-m1-reference-baseline-v1-reference-5465-COPY` vs `R20261226-163659-m1-reference-baseline-v1-reference-5465-PERTURBED`

rtol=1e-06 atol=1e-09; counts {'coef_mismatch': 1, 'agree': 9, 'support_mismatch': 1, 'output_mismatch': 1}

| case | class | max abs coef diff | deriv | forecast | support diff |
|---|---|---|---|---|---|
| burgers_small/discovery/s11/r0/system.noise=0.0 | coef_mismatch | 0.001001 | 0.0 |  |  |
| burgers_small/discovery/s11/r0/system.noise=0.01 | agree | 0 | 0.0 |  |  |
| burgers_small/discovery/s29/r0/system.noise=0.0 | agree | 0 | 0.0 |  |  |
| burgers_small/discovery/s29/r0/system.noise=0.01 | agree | 0 | 0.0 |  |  |
| lorenz/discovery/s11/r0/system.noise=0.0 | support_mismatch | 27.99 | 0.0 | 0.0 | (1, (1, 0, 0)) |
| lorenz/discovery/s11/r0/system.noise=0.01 | agree | 0 | 0.0 | 0.0 |  |
| lorenz/discovery/s29/r0/system.noise=0.0 | agree | 0 | 0.0 | 0.0 |  |
| lorenz/discovery/s29/r0/system.noise=0.01 | agree | 0 | 0.0 | 0.0 |  |
| oscillator/discovery/s11/r0/system.noise=0.0 | output_mismatch | 0 | 0.0 | inf |  |
| oscillator/discovery/s11/r0/system.noise=0.01 | agree | 0 | 0.0 | 0.0 |  |
| oscillator/discovery/s29/r0/system.noise=0.0 | agree | 0 | 0.0 | 0.0 |  |
| oscillator/discovery/s29/r0/system.noise=0.01 | agree | 0 | 0.0 | 0.0 |  |
