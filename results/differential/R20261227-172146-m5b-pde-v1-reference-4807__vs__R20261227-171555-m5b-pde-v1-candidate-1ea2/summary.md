# Differential `R20261227-172146-m5b-pde-v1-reference-4807` vs `R20261227-171555-m5b-pde-v1-candidate-1ea2`

rtol=1e-06 atol=1e-09; counts {'agree': 45, 'missing': 60, 'coef_mismatch': 29, 'support_mismatch': 16}

| case | class | max abs coef diff | deriv | forecast | support diff |
|---|---|---|---|---|---|
| burgers_nu/discovery/s11/r0/preset=strong/system.noise=0.0/method.mode=independent | agree | 4.441e-16 | 4.3716011558898324e-12 |  |  |
| burgers_nu/discovery/s11/r0/preset=strong/system.noise=0.0/method.mode=shared | agree | 2.318e-15 | 9.472436297190495e-10 |  |  |
| burgers_nu/discovery/s11/r0/preset=strong/system.noise=0.0/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s11/r0/preset=strong/system.noise=0.01/method.mode=independent | agree | 2.082e-15 | 9.821145417500998e-11 |  |  |
| burgers_nu/discovery/s11/r0/preset=strong/system.noise=0.01/method.mode=shared | agree | 4.163e-16 | 4.017391277243142e-09 |  |  |
| burgers_nu/discovery/s11/r0/preset=strong/system.noise=0.01/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s11/r0/preset=strong/system.noise=0.05/method.mode=independent | agree | 9.992e-16 | 9.576031812042167e-11 |  |  |
| burgers_nu/discovery/s11/r0/preset=strong/system.noise=0.05/method.mode=shared | agree | 4.441e-16 | 5.4220379588148965e-11 |  |  |
| burgers_nu/discovery/s11/r0/preset=strong/system.noise=0.05/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s11/r0/preset=weak/system.noise=0.0/method.mode=independent | coef_mismatch | 0.001221 | 1.858736017307274 |  |  |
| burgers_nu/discovery/s11/r0/preset=weak/system.noise=0.0/method.mode=shared | support_mismatch | 1.62 | 1.9998059458510509 |  | (0, ('pde', (1,), (), -1)), (0, ('pde', (1,), (1,), 0)), (0, ('pde', (1,), (3,), 0)), (0, ('pde', (2,), (), -1)) |
| burgers_nu/discovery/s11/r0/preset=weak/system.noise=0.0/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s11/r0/preset=weak/system.noise=0.01/method.mode=independent | coef_mismatch | 0.001541 | 1.3027957082191535 |  |  |
| burgers_nu/discovery/s11/r0/preset=weak/system.noise=0.01/method.mode=shared | support_mismatch | 1.625 | 1.9999341281003078 |  | (0, ('pde', (1,), (), -1)), (0, ('pde', (1,), (1,), 0)), (0, ('pde', (1,), (3,), 0)), (0, ('pde', (2,), (), -1)) |
| burgers_nu/discovery/s11/r0/preset=weak/system.noise=0.01/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s11/r0/preset=weak/system.noise=0.05/method.mode=independent | coef_mismatch | 0.00284 | 1.9755493035064786 |  |  |
| burgers_nu/discovery/s11/r0/preset=weak/system.noise=0.05/method.mode=shared | support_mismatch | 0.8965 | 1.9995738435970443 |  | (0, ('pde', (0,), (1,), 0)), (0, ('pde', (1,), (3,), 0)) |
| burgers_nu/discovery/s11/r0/preset=weak/system.noise=0.05/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s29/r0/preset=strong/system.noise=0.0/method.mode=independent | agree | 7.633e-16 | 3.387171707075553e-11 |  |  |
| burgers_nu/discovery/s29/r0/preset=strong/system.noise=0.0/method.mode=shared | agree | 5.551e-16 | 8.003112233119307e-12 |  |  |
| burgers_nu/discovery/s29/r0/preset=strong/system.noise=0.0/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s29/r0/preset=strong/system.noise=0.01/method.mode=independent | agree | 3.053e-15 | 4.333212841550019e-11 |  |  |
| burgers_nu/discovery/s29/r0/preset=strong/system.noise=0.01/method.mode=shared | agree | 2.331e-15 | 6.8201635980850926e-12 |  |  |
| burgers_nu/discovery/s29/r0/preset=strong/system.noise=0.01/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s29/r0/preset=strong/system.noise=0.05/method.mode=independent | agree | 1.055e-15 | 1.4781004243264117e-10 |  |  |
| burgers_nu/discovery/s29/r0/preset=strong/system.noise=0.05/method.mode=shared | agree | 9.437e-16 | 2.529091484149408e-10 |  |  |
| burgers_nu/discovery/s29/r0/preset=strong/system.noise=0.05/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s29/r0/preset=weak/system.noise=0.0/method.mode=independent | coef_mismatch | 0.00126 | 1.6885431567399982 |  |  |
| burgers_nu/discovery/s29/r0/preset=weak/system.noise=0.0/method.mode=shared | support_mismatch | 0.7823 | 1.999833592768298 |  | (0, ('pde', (0,), (1,), 0)), (0, ('pde', (0,), (3,), 0)), (0, ('pde', (1,), (2,), 0)), (0, ('pde', (1,), (3,), 0)), (0, ('pde', (2,), (2,), 0)), (0, ('pde', (2,), (3,), 0)) |
| burgers_nu/discovery/s29/r0/preset=weak/system.noise=0.0/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s29/r0/preset=weak/system.noise=0.01/method.mode=independent | coef_mismatch | 0.001235 | 1.689599902720704 |  |  |
| burgers_nu/discovery/s29/r0/preset=weak/system.noise=0.01/method.mode=shared | support_mismatch | 0.7928 | 1.9998696461689485 |  | (0, ('pde', (0,), (1,), 0)), (0, ('pde', (0,), (3,), 0)), (0, ('pde', (1,), (2,), 0)), (0, ('pde', (1,), (3,), 0)), (0, ('pde', (2,), (2,), 0)), (0, ('pde', (2,), (3,), 0)) |
| burgers_nu/discovery/s29/r0/preset=weak/system.noise=0.01/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s29/r0/preset=weak/system.noise=0.05/method.mode=independent | support_mismatch | 0.07685 | 1.9385055640923503 |  | (1, ('pde', (2,), (1,), 0)), (2, ('pde', (2,), (1,), 0)) |
| burgers_nu/discovery/s29/r0/preset=weak/system.noise=0.05/method.mode=shared | coef_mismatch | 0.1663 | 1.9999194516344692 |  |  |
| burgers_nu/discovery/s29/r0/preset=weak/system.noise=0.05/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s37/r0/preset=strong/system.noise=0.0/method.mode=independent | agree | 6.661e-16 | 6.38894884718378e-12 |  |  |
| burgers_nu/discovery/s37/r0/preset=strong/system.noise=0.0/method.mode=shared | agree | 4.996e-16 | 1.6091830109612523e-11 |  |  |
| burgers_nu/discovery/s37/r0/preset=strong/system.noise=0.0/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s37/r0/preset=strong/system.noise=0.01/method.mode=independent | agree | 2.276e-15 | 1.2851618744284682e-10 |  |  |
| burgers_nu/discovery/s37/r0/preset=strong/system.noise=0.01/method.mode=shared | agree | 5.551e-16 | 9.348080448725902e-11 |  |  |
| burgers_nu/discovery/s37/r0/preset=strong/system.noise=0.01/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s37/r0/preset=strong/system.noise=0.05/method.mode=independent | agree | 8.882e-16 | 2.7664175949540495e-11 |  |  |
| burgers_nu/discovery/s37/r0/preset=strong/system.noise=0.05/method.mode=shared | agree | 5.551e-16 | 1.702380304940534e-10 |  |  |
| burgers_nu/discovery/s37/r0/preset=strong/system.noise=0.05/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s37/r0/preset=weak/system.noise=0.0/method.mode=independent | coef_mismatch | 0.001184 | 1.8269655129966518 |  |  |
| burgers_nu/discovery/s37/r0/preset=weak/system.noise=0.0/method.mode=shared | support_mismatch | 0.4594 | 1.999779384988165 |  | (0, ('pde', (1,), (2,), 0)), (0, ('pde', (2,), (2,), 0)) |
| burgers_nu/discovery/s37/r0/preset=weak/system.noise=0.0/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s37/r0/preset=weak/system.noise=0.01/method.mode=independent | coef_mismatch | 0.00106 | 1.8422909421110927 |  |  |
| burgers_nu/discovery/s37/r0/preset=weak/system.noise=0.01/method.mode=shared | support_mismatch | 0.4601 | 1.9997679427681134 |  | (0, ('pde', (1,), (2,), 0)), (0, ('pde', (2,), (2,), 0)) |
| burgers_nu/discovery/s37/r0/preset=weak/system.noise=0.01/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s37/r0/preset=weak/system.noise=0.05/method.mode=independent | coef_mismatch | 0.002218 | 1.6702374693531312 |  |  |
| burgers_nu/discovery/s37/r0/preset=weak/system.noise=0.05/method.mode=shared | support_mismatch | 0.5017 | 1.9999345407790496 |  | (0, ('pde', (0,), (3,), 0)), (0, ('pde', (1,), (2,), 0)), (0, ('pde', (2,), (2,), 0)), (0, ('pde', (2,), (3,), 0)) |
| burgers_nu/discovery/s37/r0/preset=weak/system.noise=0.05/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s41/r0/preset=strong/system.noise=0.0/method.mode=independent | agree | 2.22e-16 | 7.777486899680449e-13 |  |  |
| burgers_nu/discovery/s41/r0/preset=strong/system.noise=0.0/method.mode=shared | agree | 4.302e-16 | 2.985186189261665e-12 |  |  |
| burgers_nu/discovery/s41/r0/preset=strong/system.noise=0.0/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s41/r0/preset=strong/system.noise=0.01/method.mode=independent | agree | 1.776e-15 | 5.308269533653218e-10 |  |  |
| burgers_nu/discovery/s41/r0/preset=strong/system.noise=0.01/method.mode=shared | agree | 2.776e-16 | 7.43882876587749e-12 |  |  |
| burgers_nu/discovery/s41/r0/preset=strong/system.noise=0.01/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s41/r0/preset=strong/system.noise=0.05/method.mode=independent | agree | 8.882e-16 | 4.715072965621649e-10 |  |  |
| burgers_nu/discovery/s41/r0/preset=strong/system.noise=0.05/method.mode=shared | agree | 8.882e-16 | 4.894854483946992e-10 |  |  |
| burgers_nu/discovery/s41/r0/preset=strong/system.noise=0.05/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s41/r0/preset=weak/system.noise=0.0/method.mode=independent | coef_mismatch | 0.001278 | 1.1068832639929507 |  |  |
| burgers_nu/discovery/s41/r0/preset=weak/system.noise=0.0/method.mode=shared | support_mismatch | 1.681 | 1.9999712357555022 |  | (0, ('pde', (0,), (1,), 0)), (0, ('pde', (1,), (1,), 0)), (0, ('pde', (1,), (2,), 0)), (0, ('pde', (2,), (2,), 0)) |
| burgers_nu/discovery/s41/r0/preset=weak/system.noise=0.0/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s41/r0/preset=weak/system.noise=0.01/method.mode=independent | coef_mismatch | 0.001492 | 1.3358314721123723 |  |  |
| burgers_nu/discovery/s41/r0/preset=weak/system.noise=0.01/method.mode=shared | support_mismatch | 1.666 | 1.999974775340082 |  | (0, ('pde', (0,), (1,), 0)), (0, ('pde', (1,), (1,), 0)) |
| burgers_nu/discovery/s41/r0/preset=weak/system.noise=0.01/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s41/r0/preset=weak/system.noise=0.05/method.mode=independent | support_mismatch | 0.1008 | 1.9705465916719804 |  | (1, ('pde', (2,), (1,), 0)), (2, ('pde', (2,), (1,), 0)) |
| burgers_nu/discovery/s41/r0/preset=weak/system.noise=0.05/method.mode=shared | support_mismatch | 1.065 | 1.9998597034793484 |  | (0, ('pde', (1,), (3,), 0)), (0, ('pde', (2,), (), -1)), (0, ('pde', (2,), (2,), 0)) |
| burgers_nu/discovery/s41/r0/preset=weak/system.noise=0.05/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s53/r0/preset=strong/system.noise=0.0/method.mode=independent | agree | 8.882e-16 | 3.9676867762505034e-11 |  |  |
| burgers_nu/discovery/s53/r0/preset=strong/system.noise=0.0/method.mode=shared | agree | 1.02e-15 | 1.0321851419067821e-10 |  |  |
| burgers_nu/discovery/s53/r0/preset=strong/system.noise=0.0/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s53/r0/preset=strong/system.noise=0.01/method.mode=independent | agree | 1.943e-15 | 1.5749603593403383e-10 |  |  |
| burgers_nu/discovery/s53/r0/preset=strong/system.noise=0.01/method.mode=shared | agree | 1.221e-15 | 9.68819565565642e-11 |  |  |
| burgers_nu/discovery/s53/r0/preset=strong/system.noise=0.01/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s53/r0/preset=strong/system.noise=0.05/method.mode=independent | agree | 5.551e-16 | 7.299406873334768e-11 |  |  |
| burgers_nu/discovery/s53/r0/preset=strong/system.noise=0.05/method.mode=shared | agree | 1.943e-15 | 2.4811486849617313e-11 |  |  |
| burgers_nu/discovery/s53/r0/preset=strong/system.noise=0.05/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s53/r0/preset=weak/system.noise=0.0/method.mode=independent | coef_mismatch | 0.001249 | 1.5886556885671115 |  |  |
| burgers_nu/discovery/s53/r0/preset=weak/system.noise=0.0/method.mode=shared | support_mismatch | 0.35 | 1.992384625742685 |  | (0, ('pde', (1,), (2,), 0)), (0, ('pde', (2,), (2,), 0)) |
| burgers_nu/discovery/s53/r0/preset=weak/system.noise=0.0/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s53/r0/preset=weak/system.noise=0.01/method.mode=independent | coef_mismatch | 0.001944 | 1.8231730989148875 |  |  |
| burgers_nu/discovery/s53/r0/preset=weak/system.noise=0.01/method.mode=shared | support_mismatch | 0.3451 | 1.9945672229223372 |  | (0, ('pde', (1,), (2,), 0)), (0, ('pde', (2,), (2,), 0)) |
| burgers_nu/discovery/s53/r0/preset=weak/system.noise=0.01/method.mode=shared_support | missing |  |  |  |  |
| burgers_nu/discovery/s53/r0/preset=weak/system.noise=0.05/method.mode=independent | coef_mismatch | 0.007323 | 1.9253477206190073 |  |  |
| burgers_nu/discovery/s53/r0/preset=weak/system.noise=0.05/method.mode=shared | support_mismatch | 1.225 | 1.9998725374917021 |  | (0, ('pde', (0,), (1,), 0)), (0, ('pde', (1,), (2,), 0)), (0, ('pde', (1,), (3,), 0)), (0, ('pde', (2,), (), -1)), (0, ('pde', (2,), (2,), 0)) |
| burgers_nu/discovery/s53/r0/preset=weak/system.noise=0.05/method.mode=shared_support | missing |  |  |  |  |
| burgers_pde/discovery/s11/r0/preset=strong/system.noise=0.0/method.mode=shared | agree | 2.22e-16 | 1.840965299584456e-12 |  |  |
| burgers_pde/discovery/s11/r0/preset=strong/system.noise=0.01/method.mode=shared | agree | 1.665e-15 | 4.072740924679122e-12 |  |  |
| burgers_pde/discovery/s11/r0/preset=strong/system.noise=0.05/method.mode=shared | agree | 6.661e-16 | 1.8918466527802908e-11 |  |  |
| burgers_pde/discovery/s11/r0/preset=weak/system.noise=0.0/method.mode=shared | coef_mismatch | 0.001221 | 1.858736017307274 |  |  |
| burgers_pde/discovery/s11/r0/preset=weak/system.noise=0.01/method.mode=shared | coef_mismatch | 0.001588 | 0.9882329568381245 |  |  |
| burgers_pde/discovery/s11/r0/preset=weak/system.noise=0.05/method.mode=shared | coef_mismatch | 0.003078 | 1.6000287045805206 |  |  |
| burgers_pde/discovery/s29/r0/preset=strong/system.noise=0.0/method.mode=shared | agree | 2.22e-16 | 2.649732058800028e-12 |  |  |
| burgers_pde/discovery/s29/r0/preset=strong/system.noise=0.01/method.mode=shared | agree | 1.221e-15 | 7.60573778770677e-12 |  |  |
| burgers_pde/discovery/s29/r0/preset=strong/system.noise=0.05/method.mode=shared | agree | 1.554e-15 | 1.6870533198756269e-12 |  |  |
| burgers_pde/discovery/s29/r0/preset=weak/system.noise=0.0/method.mode=shared | coef_mismatch | 0.00126 | 1.4896655172421454 |  |  |
| burgers_pde/discovery/s29/r0/preset=weak/system.noise=0.01/method.mode=shared | coef_mismatch | 0.001229 | 1.4172041223944287 |  |  |
| burgers_pde/discovery/s29/r0/preset=weak/system.noise=0.05/method.mode=shared | coef_mismatch | 0.001099 | 1.883663067431788 |  |  |
| burgers_pde/discovery/s37/r0/preset=strong/system.noise=0.0/method.mode=shared | agree | 1.388e-17 | 1.0467097811970358e-13 |  |  |
| burgers_pde/discovery/s37/r0/preset=strong/system.noise=0.01/method.mode=shared | agree | 1.277e-15 | 1.161250042667595e-12 |  |  |
| burgers_pde/discovery/s37/r0/preset=strong/system.noise=0.05/method.mode=shared | agree | 6.106e-16 | 3.072026417217295e-11 |  |  |
| burgers_pde/discovery/s37/r0/preset=weak/system.noise=0.0/method.mode=shared | coef_mismatch | 0.001184 | 1.8269655129966518 |  |  |
| burgers_pde/discovery/s37/r0/preset=weak/system.noise=0.01/method.mode=shared | coef_mismatch | 0.0006126 | 1.8756883937506503 |  |  |
| burgers_pde/discovery/s37/r0/preset=weak/system.noise=0.05/method.mode=shared | coef_mismatch | 0.00164 | 1.5936349051059082 |  |  |
| burgers_pde/discovery/s41/r0/preset=strong/system.noise=0.0/method.mode=shared | agree | 4.163e-17 | 2.21501676505632e-13 |  |  |
| burgers_pde/discovery/s41/r0/preset=strong/system.noise=0.01/method.mode=shared | agree | 2.554e-15 | 7.994778939269249e-13 |  |  |
| burgers_pde/discovery/s41/r0/preset=strong/system.noise=0.05/method.mode=shared | agree | 3.331e-16 | 2.0433408606914193e-10 |  |  |
| burgers_pde/discovery/s41/r0/preset=weak/system.noise=0.0/method.mode=shared | coef_mismatch | 0.001278 | 1.1068832639929507 |  |  |
| burgers_pde/discovery/s41/r0/preset=weak/system.noise=0.01/method.mode=shared | coef_mismatch | 0.001529 | 1.0972903653231454 |  |  |
| burgers_pde/discovery/s41/r0/preset=weak/system.noise=0.05/method.mode=shared | coef_mismatch | 0.002548 | 1.0802258861073315 |  |  |
| burgers_pde/discovery/s53/r0/preset=strong/system.noise=0.0/method.mode=shared | agree | 6.661e-16 | 3.9676867762505034e-11 |  |  |
| burgers_pde/discovery/s53/r0/preset=strong/system.noise=0.01/method.mode=shared | agree | 3.164e-15 | 5.4742882852643e-13 |  |  |
| burgers_pde/discovery/s53/r0/preset=strong/system.noise=0.05/method.mode=shared | agree | 2.359e-16 | 8.650509218971805e-11 |  |  |
| burgers_pde/discovery/s53/r0/preset=weak/system.noise=0.0/method.mode=shared | coef_mismatch | 0.001249 | 1.3035100258907422 |  |  |
| burgers_pde/discovery/s53/r0/preset=weak/system.noise=0.01/method.mode=shared | coef_mismatch | 0.0006492 | 1.8427497292540205 |  |  |
| burgers_pde/discovery/s53/r0/preset=weak/system.noise=0.05/method.mode=shared | coef_mismatch | 0.001742 | 1.9074183583271425 |  |  |
| lambda_omega/discovery/s11/r0/preset=strong/system.noise=0.0/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s11/r0/preset=strong/system.noise=0.01/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s11/r0/preset=strong/system.noise=0.05/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s11/r0/preset=weak/system.noise=0.0/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s11/r0/preset=weak/system.noise=0.01/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s11/r0/preset=weak/system.noise=0.05/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s29/r0/preset=strong/system.noise=0.0/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s29/r0/preset=strong/system.noise=0.01/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s29/r0/preset=strong/system.noise=0.05/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s29/r0/preset=weak/system.noise=0.0/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s29/r0/preset=weak/system.noise=0.01/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s29/r0/preset=weak/system.noise=0.05/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s37/r0/preset=strong/system.noise=0.0/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s37/r0/preset=strong/system.noise=0.01/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s37/r0/preset=strong/system.noise=0.05/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s37/r0/preset=weak/system.noise=0.0/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s37/r0/preset=weak/system.noise=0.01/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s37/r0/preset=weak/system.noise=0.05/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s41/r0/preset=strong/system.noise=0.0/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s41/r0/preset=strong/system.noise=0.01/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s41/r0/preset=strong/system.noise=0.05/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s41/r0/preset=weak/system.noise=0.0/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s41/r0/preset=weak/system.noise=0.01/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s41/r0/preset=weak/system.noise=0.05/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s53/r0/preset=strong/system.noise=0.0/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s53/r0/preset=strong/system.noise=0.01/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s53/r0/preset=strong/system.noise=0.05/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s53/r0/preset=weak/system.noise=0.0/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s53/r0/preset=weak/system.noise=0.01/method.mode=shared | missing |  |  |  |  |
| lambda_omega/discovery/s53/r0/preset=weak/system.noise=0.05/method.mode=shared | missing |  |  |  |  |
