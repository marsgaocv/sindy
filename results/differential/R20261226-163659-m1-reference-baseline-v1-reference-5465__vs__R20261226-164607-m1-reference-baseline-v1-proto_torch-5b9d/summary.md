# Differential `R20261226-163659-m1-reference-baseline-v1-reference-5465` vs `R20261226-164607-m1-reference-baseline-v1-proto_torch-5b9d`

rtol=1e-06 atol=1e-09; counts {'missing': 4, 'agree': 8}

| case | class | max abs coef diff | deriv | forecast | support diff |
|---|---|---|---|---|---|
| burgers_small/discovery/s11/r0/system.noise=0.0 | missing |  |  |  |  |
| burgers_small/discovery/s11/r0/system.noise=0.01 | missing |  |  |  |  |
| burgers_small/discovery/s29/r0/system.noise=0.0 | missing |  |  |  |  |
| burgers_small/discovery/s29/r0/system.noise=0.01 | missing |  |  |  |  |
| lorenz/discovery/s11/r0/system.noise=0.0 | agree | 8.527e-14 | 2.7807020892190263e-11 | 0.00020922874414774456 |  |
| lorenz/discovery/s11/r0/system.noise=0.01 | agree | 2.487e-13 | 2.571033700820241e-11 | 0.004496719676259345 |  |
| lorenz/discovery/s29/r0/system.noise=0.0 | agree | 5.08e-13 | 4.353721053350919e-10 | 0.02236955335483511 |  |
| lorenz/discovery/s29/r0/system.noise=0.01 | agree | 1.361e-12 | 6.622968541034651e-11 | 0.007883120355214074 |  |
| oscillator/discovery/s11/r0/system.noise=0.0 | agree | 2.665e-15 | 7.427794650223739e-14 | 4.201860702081328e-05 |  |
| oscillator/discovery/s11/r0/system.noise=0.01 | agree | 1.776e-15 | 4.746525028077862e-13 | 0.0001501114642066503 |  |
| oscillator/discovery/s29/r0/system.noise=0.0 | agree | 8.882e-16 | 9.415731395732783e-14 | 2.655900509851979e-05 |  |
| oscillator/discovery/s29/r0/system.noise=0.01 | agree | 1.11e-15 | 1.327748034549545e-13 | 3.0080450810777424e-05 |  |
