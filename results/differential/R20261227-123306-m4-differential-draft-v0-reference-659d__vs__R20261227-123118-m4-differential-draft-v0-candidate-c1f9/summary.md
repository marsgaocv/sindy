# Differential `R20261227-123306-m4-differential-draft-v0-reference-659d` vs `R20261227-123118-m4-differential-draft-v0-candidate-c1f9`

rtol=1e-06 atol=1e-09; counts {'agree': 20, 'support_mismatch': 2, 'output_mismatch': 4}

| case | class | max abs coef diff | deriv | forecast | support diff |
|---|---|---|---|---|---|
| duffing/discovery/s11/r0/preset=independent/system.noise=0.0 | agree | 4.918e-14 | 1.055765953858958e-11 | 6.0725578758832065e-09 |  |
| duffing/discovery/s11/r0/preset=irregular/system.noise=0.0 | agree | 2.909e-14 | 1.9244398651299983e-11 | 8.068600063727074e-10 |  |
| duffing/discovery/s11/r0/preset=multi_shared/system.noise=0.0 | agree | 3.186e-14 | 1.0528829495535686e-11 | 3.628035753052496e-10 |  |
| forced_oscillator/discovery/s11/r0/preset=control/system.noise=0.0 | agree | 1.554e-15 | 1.9406496940913872e-13 | 3.027823701505154e-09 |  |
| forced_oscillator/discovery/s11/r0/preset=control_independent/system.noise=0.0 | agree | 3.109e-15 | 1.1384933278103196e-13 | 3.1969270203314095e-09 |  |
| forced_oscillator/discovery/s11/r0/preset=control_irregular/system.noise=0.0 | agree | 3.553e-15 | 3.779340497728505e-13 | 6.533783654932566e-08 |  |
| henon/discovery/s11/r0/preset=discrete/system.noise=0.0 | support_mismatch | 1.4 | 1.0 |  | (0, (0, 0)), (0, (0, 1)), (0, (2, 0)), (1, (1, 0)) |
| henon/discovery/s11/r0/preset=discrete_independent/system.noise=0.0 | support_mismatch | 1.4 | 1.0 |  | (0, (0, 0)), (0, (0, 1)), (0, (2, 0)), (1, (1, 0)), (2, (0, 0)), (2, (0, 1)), (2, (2, 0)), (3, (1, 0)) |
| lorenz/discovery/s11/r0/preset=independent/system.noise=0.0 | output_mismatch | 1.624e-12 | 2.2747946919447568e-11 | 8.973590658761469e-05 |  |
| lorenz/discovery/s11/r0/preset=irregular/system.noise=0.0 | output_mismatch | 6.217e-13 | 8.406364406669507e-10 | 6.582787595255542e-05 |  |
| lorenz/discovery/s11/r0/preset=irregular_fd1/system.noise=0.0 | agree | 6.786e-13 | 1.676995462734293e-10 | 2.4341577056074664e-09 |  |
| lorenz/discovery/s11/r0/preset=multi_shared/system.noise=0.0 | output_mismatch | 1.421e-12 | 3.1040892591292547e-10 | 1.9886874165234156e-05 |  |
| lorenz/discovery/s11/r0/preset=multi_sr3/system.noise=0.0 | output_mismatch | 4.167e-12 | 1.8400803280315243e-09 | 4.270975600969102e-05 |  |
| lotka_volterra/discovery/s11/r0/preset=independent/system.noise=0.0 | agree | 1.332e-14 | 3.5384468786109143e-12 | 3.3110973628031925e-14 |  |
| lotka_volterra/discovery/s11/r0/preset=irregular/system.noise=0.0 | agree | 2.776e-15 | 5.828604554266151e-12 | 1.3402239660416308e-14 |  |
| lotka_volterra/discovery/s11/r0/preset=multi_shared/system.noise=0.0 | agree | 4.219e-15 | 3.756748685062623e-12 | 1.444937602068195e-14 |  |
| lotka_volterra/discovery/s11/r0/preset=tensor/system.noise=0.0 | agree | 4.441e-15 | 8.998895414892316e-12 | 3.3158280847833743e-14 |  |
| oscillator/discovery/s11/r0/preset=independent/system.noise=0.0 | agree | 1.998e-15 | 2.4634740328416827e-13 | 2.288159163647036e-10 |  |
| oscillator/discovery/s11/r0/preset=irregular/system.noise=0.0 | agree | 2.665e-15 | 1.241992091204896e-12 | 1.4947030509372527e-10 |  |
| oscillator/discovery/s11/r0/preset=irregular_fd1/system.noise=0.0 | agree | 3.553e-15 | 5.332714820990874e-12 | 2.8726015418744248e-09 |  |
| oscillator/discovery/s11/r0/preset=multi_shared/system.noise=0.0 | agree | 1.332e-15 | 7.412208630001271e-14 | 2.0456581014812103e-10 |  |
| oscillator/discovery/s11/r0/preset=multi_sr3/system.noise=0.0 | agree | 3.775e-15 | 2.083696150492889e-15 | 6.481536309995453e-11 |  |
| van_der_pol/discovery/s11/r0/preset=independent/system.noise=0.0 | agree | 1.055e-15 | 2.278848606462589e-13 | 4.680265296475391e-10 |  |
| van_der_pol/discovery/s11/r0/preset=irregular/system.noise=0.0 | agree | 1.554e-15 | 6.56970448494295e-13 | 3.853668129674764e-10 |  |
| van_der_pol/discovery/s11/r0/preset=multi_shared/system.noise=0.0 | agree | 3.053e-15 | 5.84356897742238e-13 | 1.087881011278383e-09 |  |
| van_der_pol/discovery/s11/r0/preset=tensor/system.noise=0.0 | agree | 2.22e-15 | 3.5502410871742427e-13 | 6.728153775587829e-10 |  |
