# Differential `R20261226-163659-m1-reference-baseline-v1-reference-5465` vs `R20261226-164435-m1-reference-baseline-v1-proto_numpy-6817`

rtol=1e-06 atol=1e-09; counts {'agree': 4, 'output_mismatch': 8}

| case | class | max abs coef diff | deriv | forecast | support diff |
|---|---|---|---|---|---|
| burgers_small/discovery/s11/r0/system.noise=0.0 | agree | 4.219e-15 | 1.0125292814047288e-11 |  |  |
| burgers_small/discovery/s11/r0/system.noise=0.01 | agree | 7.955e-14 | 1.1834487050534465e-10 |  |  |
| burgers_small/discovery/s29/r0/system.noise=0.0 | agree | 2.22e-15 | 7.341647639444846e-12 |  |  |
| burgers_small/discovery/s29/r0/system.noise=0.01 | agree | 4.08e-14 | 4.739852451842004e-12 |  |  |
| lorenz/discovery/s11/r0/system.noise=0.0 | output_mismatch | 3.659e-13 | 3.90332502035245e-11 | 0.00020923010167123648 |  |
| lorenz/discovery/s11/r0/system.noise=0.01 | output_mismatch | 4.015e-13 | 3.8859839392977127e-11 | 0.004496676058091976 |  |
| lorenz/discovery/s29/r0/system.noise=0.0 | output_mismatch | 2.7e-13 | 3.786245789307436e-10 | 0.02237002969539665 |  |
| lorenz/discovery/s29/r0/system.noise=0.01 | output_mismatch | 2.03e-12 | 5.974602498428115e-11 | 0.00788260163384961 |  |
| oscillator/discovery/s11/r0/system.noise=0.0 | output_mismatch | 2.887e-15 | 2.880800860149799e-14 | 4.2018607420063293e-05 |  |
| oscillator/discovery/s11/r0/system.noise=0.01 | output_mismatch | 5.329e-15 | 8.387144859271879e-13 | 0.0001501114134179751 |  |
| oscillator/discovery/s29/r0/system.noise=0.0 | output_mismatch | 6.245e-16 | 1.976584834981868e-13 | 2.6559000971526317e-05 |  |
| oscillator/discovery/s29/r0/system.noise=0.01 | output_mismatch | 2.665e-15 | 1.035964696311873e-13 | 3.0080440998916506e-05 |  |
