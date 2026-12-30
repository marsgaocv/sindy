# M8f Phase C analysis output

run: `research/m8f/runs/R20261230-124614-m8f-c`; rows 31200; seeds [6401, 6430, 30]; generator failures 0; identity checks {'n': 480, 'max_abs_diff': 0.0}

## Overall (equal weight over systems; exact %, 95 % CI)

| form/arm | exact % | CI | F1 | mean coef rel err | failures | n |
|---|---|---|---|---|---|---|
| weak/A_default | 58.6 | [58.0, 59.2] | 0.767 | 0.202 | 0 | 2400 |
| weak/B1_rel0.05 | 19.5 | [18.1, 20.8] | 0.472 | 0.451 | 0 | 2400 |
| weak/B2_rel1e-3 | 38.5 | [36.8, 40.0] | 0.693 | 0.235 | 0 | 2400 |
| weak/C1_norm_phys | 17.1 | [15.6, 18.3] | 0.533 | 0.339 | 0 | 2400 |
| weak/C1b_norm_phys_1e-3 | 49.2 | [46.5, 51.8] | 0.808 | 0.0363 | 0 | 2400 |
| weak/C2_norm_normalized | 9.3 | [6.9, 11.7] | 0.499 | 0.183 | 0 | 2400 |
| weak/D_valsel | 65.3 | [63.3, 67.4] | 0.883 | 0.0239 | 0 | 2400 |
| weak/E_fixed1e-5 | 69.6 | [68.5, 70.6] | 0.868 | 0.0195 | 0 | 2400 |
| weak/F_alpha0 | 78.9 | [77.9, 79.8] | 0.922 | 0.00681 | 0 | 2400 |
| strong/A_default | 23.6 | [22.8, 24.4] | 0.459 | 0.564 | 0 | 2400 |
| strong/C1_norm_phys | 5.5 | [5.0, 6.1] | 0.313 | 0.713 | 0 | 2400 |
| strong/E_fixed1e-5 | 28.7 | [27.8, 29.5] | 0.497 | 0.526 | 0 | 2400 |
| strong/F_alpha0 | 28.7 | [27.8, 29.5] | 0.494 | 0.525 | 0 | 2400 |

## Primary contrasts (exact recovery, pp)

| id | contrast | estimate | 95 % CI | p | p Holm | reject | per system (burgers/heat/ks/lambda_omega) |
|---|---|---|---|---|---|---|---|
| P1 | C1_norm_phys − A_default | -41.5 | [-43.0, -40.3] | 5e-05 | 0.00025 | True | -40.0/-42.5/-29.5/-54.2 |
| P2 | B2_rel1e-3 − A_default | -20.2 | [-21.9, -18.5] | 5e-05 | 0.00025 | True | -19.8/-21.3/-36.2/-3.3 |
| P3 | D_valsel − A_default | +6.7 | [+4.6, +8.8] | 5e-05 | 0.00025 | True | +16.0/-9.0/+9.8/+10.0 |
| P4 | C1_norm_phys − E_fixed1e-5 | -52.5 | [-54.0, -51.3] | 5e-05 | 0.00025 | True | -57.0/-35.7/-62.7/-54.8 |
| P5 | D_valsel − E_fixed1e-5 | -4.3 | [-6.2, -2.5] | 0.00505 | 0.00505 | True | -1.0/-2.2/-23.3/+9.3 |

## Secondary contrasts (exact recovery, pp)

| id | contrast | estimate | 95 % CI | p | p Holm | reject | per system (burgers/heat/ks/lambda_omega) |
|---|---|---|---|---|---|---|---|
| S1 | F_alpha0 − A_default | +20.3 | [+19.3, +21.2] | 5e-05 | nan | – | +32.7/-17.3/+34.8/+30.8 |
| S2 | C1b_norm_phys_1e-3 − A_default | -9.4 | [-12.0, -6.9] | 5e-05 | nan | – | -2.8/-29.3/+11.8/-17.3 |
| S3 | B1_rel0.05 − A_default | -39.1 | [-40.6, -37.7] | 5e-05 | nan | – | -28.7/-33.3/-40.3/-54.2 |
| S4 | C2_norm_normalized − A_default | -49.3 | [-51.7, -46.9] | 5e-05 | nan | – | -40.0/-62.7/-40.3/-54.2 |
| S5 | B2_rel1e-3 − E_fixed1e-5 | -31.2 | [-32.9, -29.5] | 5e-05 | nan | – | -36.8/-14.5/-69.3/-4.0 |
| S6 | D_valsel − F_alpha0 | -13.5 | [-15.5, -11.5] | 5e-05 | nan | – | -16.7/+8.3/-25.0/-20.8 |
| S7 | C1b_norm_phys_1e-3 − F_alpha0 | -29.7 | [-32.0, -27.5] | 5e-05 | nan | – | -35.5/-12.0/-23.0/-48.2 |
| S8 | E_fixed1e-5 − F_alpha0 | -9.3 | [-10.0, -8.5] | 5e-05 | nan | – | -15.7/+10.5/-1.7/-30.2 |

## F1 contrasts

| id | contrast | estimate | 95 % CI | p |
|---|---|---|---|---|
| P1 | C1_norm_phys − A_default | -0.2343 | [-0.2507, -0.2211] | 5e-05 |
| P2 | B2_rel1e-3 − A_default | -0.0743 | [-0.0905, -0.0590] | 5e-05 |
| P3 | D_valsel − A_default | +0.1159 | [+0.1063, +0.1254] | 5e-05 |
| P4 | C1_norm_phys − E_fixed1e-5 | -0.3345 | [-0.3514, -0.3205] | 5e-05 |
| P5 | D_valsel − E_fixed1e-5 | +0.0158 | [+0.0079, +0.0235] | 0.0783 |
| S1 | F_alpha0 − A_default | +0.1542 | [+0.1465, +0.1618] | 5e-05 |
| S2 | C1b_norm_phys_1e-3 − A_default | +0.0404 | [+0.0282, +0.0522] | 0.0018 |
| S3 | B1_rel0.05 − A_default | -0.2954 | [-0.3114, -0.2800] | 5e-05 |
| S4 | C2_norm_normalized − A_default | -0.2687 | [-0.2835, -0.2546] | 5e-05 |
| S5 | B2_rel1e-3 − E_fixed1e-5 | -0.1745 | [-0.1907, -0.1582] | 5e-05 |
| S6 | D_valsel − F_alpha0 | -0.0383 | [-0.0464, -0.0302] | 5e-05 |
| S7 | C1b_norm_phys_1e-3 − F_alpha0 | -0.1138 | [-0.1289, -0.1004] | 5e-05 |
| S8 | E_fixed1e-5 − F_alpha0 | -0.0541 | [-0.0574, -0.0509] | 5e-05 |

## Mean coefficient relative error contrasts (lower is better)

| id | contrast | estimate | 95 % CI | p |
|---|---|---|---|---|
| P1 | C1_norm_phys − A_default | +0.1373 | [+0.1209, +0.1599] | 5e-05 |
| P2 | B2_rel1e-3 − A_default | +0.0337 | [+0.0184, +0.0497] | 0.2678 |
| P3 | D_valsel − A_default | -0.1777 | [-0.1871, -0.1684] | 5e-05 |
| P4 | C1_norm_phys − E_fixed1e-5 | +0.3193 | [+0.2998, +0.3429] | 5e-05 |
| P5 | D_valsel − E_fixed1e-5 | +0.0043 | [-0.0027, +0.0122] | 0.3982 |
| S1 | F_alpha0 − A_default | -0.1947 | [-0.2057, -0.1840] | 5e-05 |
| S2 | C1b_norm_phys_1e-3 − A_default | -0.1652 | [-0.1794, -0.1503] | 5e-05 |
| S3 | B1_rel0.05 − A_default | +0.2496 | [+0.2331, +0.2660] | 5e-05 |
| S4 | C2_norm_normalized − A_default | -0.0181 | [-0.0300, -0.0066] | 0.3017 |
| S5 | B2_rel1e-3 − E_fixed1e-5 | +0.2157 | [+0.1991, +0.2337] | 5e-05 |
| S6 | D_valsel − F_alpha0 | +0.0170 | [+0.0105, +0.0246] | 5e-05 |
| S7 | C1b_norm_phys_1e-3 − F_alpha0 | +0.0295 | [+0.0123, +0.0499] | 5e-05 |
| S8 | E_fixed1e-5 − F_alpha0 | +0.0127 | [+0.0104, +0.0151] | 5e-05 |

## Scale invariance (weak form)

| arm | support identical across 5 scales % | CI | exact at all scales % |
|---|---|---|---|
| A_default | 25.0 | [25.0, 25.0] | 25.0 |
| B1_rel0.05 | 3.8 | [1.2, 6.2] | 0.0 |
| B2_rel1e-3 | 10.2 | [7.1, 13.1] | 10.2 |
| C1_norm_phys | 0.0 | [0.0, 0.0] | 0.0 |
| C1b_norm_phys_1e-3 | 3.1 | [1.0, 5.4] | 3.1 |
| C2_norm_normalized | 0.0 | [0.0, 0.0] | 0.0 |
| D_valsel | 22.3 | [19.8, 24.8] | 22.3 |
| E_fixed1e-5 | 18.3 | [17.3, 19.4] | 18.3 |
| F_alpha0 | 32.3 | [30.6, 34.0] | 32.3 |

| contrast | estimate pp | CI | p |
|---|---|---|---|
| C1_norm_phys-A_default | -25.0 | [-25.0, -25.0] | 5e-05 |
| B2_rel1e-3-A_default | -14.8 | [-17.7, -11.9] | 5e-05 |
| D_valsel-A_default | -2.7 | [-5.2, -0.2] | 0.2388 |
| F_alpha0-A_default | +7.3 | [+5.6, +9.0] | 0.0543 |
| C1b_norm_phys_1e-3-A_default | -21.9 | [-24.0, -19.6] | 5e-05 |

## Exact recovery %, weak form, system × noise

| system | level | A_default | B1_rel0.05 | B2_rel1e-3 | C1_norm_phys | C1b_norm_phys_1e-3 | C2_norm_normalized | D_valsel | E_fixed1e-5 | F_alpha0 |
|---|---|---|---|---|---|---|---|---|---|---|
| burgers | 0.0 | 40.0 | 11.3 | 20.0 | 0.0 | 37.3 | 0.0 | 79.3 | 60.0 | 100.0 |
| burgers | 0.001 | 40.0 | 11.3 | 20.0 | 0.0 | 37.3 | 0.0 | 56.7 | 60.0 | 80.7 |
| burgers | 0.01 | 40.0 | 11.3 | 20.0 | 0.0 | 38.7 | 0.0 | 44.0 | 58.7 | 60.7 |
| burgers | 0.05 | 40.0 | 11.3 | 20.7 | 0.0 | 35.3 | 0.0 | 44.0 | 49.3 | 49.3 |
| heat | 0.0 | 100.0 | 68.7 | 90.0 | 58.0 | 78.7 | 39.3 | 100.0 | 100.0 | 100.0 |
| heat | 0.001 | 100.0 | 68.7 | 90.0 | 58.0 | 76.7 | 39.3 | 99.3 | 100.0 | 96.7 |
| heat | 0.01 | 100.0 | 68.7 | 84.0 | 58.0 | 66.7 | 35.3 | 86.0 | 97.3 | 74.0 |
| heat | 0.05 | 100.0 | 60.7 | 50.7 | 56.0 | 60.7 | 35.3 | 78.7 | 75.3 | 60.0 |
| ks | 0.0 | 40.7 | 0.0 | 4.0 | 10.7 | 51.3 | 0.0 | 51.3 | 74.7 | 76.7 |
| ks | 0.001 | 40.7 | 0.0 | 4.0 | 10.7 | 50.7 | 0.0 | 49.3 | 74.7 | 76.7 |
| ks | 0.01 | 40.0 | 0.0 | 4.0 | 10.7 | 50.0 | 0.0 | 50.0 | 75.3 | 77.3 |
| ks | 0.05 | 40.0 | 0.0 | 4.7 | 11.3 | 56.7 | 0.0 | 50.0 | 69.3 | 70.0 |
| lambda_omega | 0.0 | 59.3 | 0.0 | 54.7 | 0.0 | 37.3 | 0.0 | 63.3 | 60.0 | 100.0 |
| lambda_omega | 0.001 | 59.3 | 0.0 | 54.7 | 0.0 | 37.3 | 0.0 | 80.0 | 60.0 | 100.0 |
| lambda_omega | 0.01 | 59.3 | 0.0 | 54.7 | 0.0 | 38.0 | 0.0 | 68.0 | 60.0 | 82.0 |
| lambda_omega | 0.05 | 38.7 | 0.0 | 39.3 | 0.0 | 34.7 | 0.0 | 45.3 | 39.3 | 58.0 |

## Exact recovery %, weak form, system × scale

| system | level | A_default | B1_rel0.05 | B2_rel1e-3 | C1_norm_phys | C1b_norm_phys_1e-3 | C2_norm_normalized | D_valsel | E_fixed1e-5 | F_alpha0 |
|---|---|---|---|---|---|---|---|---|---|---|
| burgers | base | 0.0 | 0.0 | 0.8 | 0.0 | 0.0 | 0.0 | 28.3 | 85.0 | 85.8 |
| burgers | amp0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 20.8 | 0.0 | 26.7 |
| burgers | amp10 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 100.0 | 100.0 | 100.0 |
| burgers | units0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 30.8 | 0.0 | 50.8 |
| burgers | units10 | 100.0 | 56.7 | 100.0 | 0.0 | 85.8 | 0.0 | 100.0 | 100.0 | 100.0 |
| heat | base | 100.0 | 92.5 | 100.0 | 95.8 | 100.0 | 56.7 | 100.0 | 100.0 | 100.0 |
| heat | amp0.1 | 100.0 | 96.7 | 71.7 | 0.0 | 14.2 | 16.7 | 68.3 | 94.2 | 49.2 |
| heat | amp10 | 100.0 | 0.0 | 61.7 | 95.8 | 100.0 | 0.0 | 100.0 | 100.0 | 100.0 |
| heat | units0.1 | 100.0 | 94.2 | 73.3 | 0.0 | 39.2 | 56.7 | 86.7 | 71.7 | 64.2 |
| heat | units10 | 100.0 | 50.0 | 86.7 | 95.8 | 100.0 | 56.7 | 100.0 | 100.0 | 100.0 |
| ks | base | 99.2 | 0.0 | 0.0 | 0.0 | 76.7 | 0.0 | 87.5 | 100.0 | 100.0 |
| ks | amp0.1 | 0.0 | 0.0 | 20.8 | 0.0 | 75.0 | 0.0 | 55.0 | 94.2 | 95.8 |
| ks | amp10 | 100.0 | 0.0 | 0.0 | 54.2 | 82.5 | 0.0 | 75.0 | 100.0 | 100.0 |
| ks | units0.1 | 1.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.7 | 1.7 |
| ks | units10 | 0.8 | 0.0 | 0.0 | 0.0 | 26.7 | 0.0 | 33.3 | 71.7 | 78.3 |
| lambda_omega | base | 96.7 | 0.0 | 100.0 | 0.0 | 95.0 | 0.0 | 93.3 | 100.0 | 100.0 |
| lambda_omega | amp0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 83.3 | 0.0 | 70.8 | 0.0 | 98.3 |
| lambda_omega | amp10 | 82.5 | 0.0 | 81.7 | 0.0 | 0.0 | 0.0 | 64.2 | 82.5 | 82.5 |
| lambda_omega | units0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 24.2 | 0.0 | 52.5 |
| lambda_omega | units10 | 91.7 | 0.0 | 72.5 | 0.0 | 5.8 | 0.0 | 68.3 | 91.7 | 91.7 |

## Exact recovery %, strong form, system × noise

| system | level | A_default | C1_norm_phys | E_fixed1e-5 | F_alpha0 |
|---|---|---|---|---|---|
| burgers | 0.0 | 39.3 | 0.0 | 62.0 | 62.0 |
| burgers | 0.001 | 0.0 | 0.0 | 0.0 | 0.0 |
| burgers | 0.01 | 0.0 | 0.0 | 0.0 | 0.0 |
| burgers | 0.05 | 0.0 | 0.0 | 0.0 | 0.0 |
| heat | 0.0 | 98.7 | 58.7 | 98.7 | 95.3 |
| heat | 0.001 | 41.3 | 30.0 | 40.7 | 40.7 |
| heat | 0.01 | 0.0 | 0.0 | 0.0 | 0.0 |
| heat | 0.05 | 0.0 | 0.0 | 0.0 | 0.0 |
| ks | 0.0 | 46.0 | 0.0 | 47.3 | 47.3 |
| ks | 0.001 | 0.0 | 0.0 | 0.0 | 0.0 |
| ks | 0.01 | 0.0 | 0.0 | 0.0 | 0.0 |
| ks | 0.05 | 0.0 | 0.0 | 0.0 | 0.0 |
| lambda_omega | 0.0 | 68.7 | 0.0 | 88.7 | 88.7 |
| lambda_omega | 0.001 | 62.7 | 0.0 | 83.3 | 83.3 |
| lambda_omega | 0.01 | 21.3 | 0.0 | 38.0 | 41.3 |
| lambda_omega | 0.05 | 0.0 | 0.0 | 0.0 | 0.0 |

## Exact recovery %, strong form, system × scale

| system | level | A_default | C1_norm_phys | E_fixed1e-5 | F_alpha0 |
|---|---|---|---|---|---|
| burgers | base | 21.7 | 0.0 | 25.0 | 25.0 |
| burgers | amp0.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| burgers | amp10 | 25.0 | 0.0 | 25.0 | 25.0 |
| burgers | units0.1 | 2.5 | 0.0 | 2.5 | 2.5 |
| burgers | units10 | 0.0 | 0.0 | 25.0 | 25.0 |
| heat | base | 40.8 | 33.3 | 40.8 | 40.8 |
| heat | amp0.1 | 25.8 | 0.0 | 25.0 | 20.8 |
| heat | amp10 | 41.7 | 35.0 | 41.7 | 41.7 |
| heat | units0.1 | 23.3 | 0.0 | 23.3 | 23.3 |
| heat | units10 | 43.3 | 42.5 | 43.3 | 43.3 |
| ks | base | 23.3 | 0.0 | 23.3 | 23.3 |
| ks | amp0.1 | 15.8 | 0.0 | 17.5 | 17.5 |
| ks | amp10 | 18.3 | 0.0 | 18.3 | 18.3 |
| ks | units0.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| ks | units10 | 0.0 | 0.0 | 0.0 | 0.0 |
| lambda_omega | base | 75.0 | 0.0 | 75.0 | 75.0 |
| lambda_omega | amp0.1 | 0.0 | 0.0 | 70.8 | 75.0 |
| lambda_omega | amp10 | 50.0 | 0.0 | 50.0 | 50.0 |
| lambda_omega | units0.1 | 14.2 | 0.0 | 15.0 | 15.0 |
| lambda_omega | units10 | 51.7 | 0.0 | 51.7 | 51.7 |

## Median max coefficient relative error among exact recoveries (weak)

| system | noise | A_default | B1_rel0.05 | B2_rel1e-3 | C1_norm_phys | C1b_norm_phys_1e-3 | C2_norm_normalized | D_valsel | E_fixed1e-5 | F_alpha0 |
|---|---|---|---|---|---|---|---|---|---|---|
| burgers | 0.0 | 1.3e-07 | 1.4e-07 | 1.3e-07 | – | 1.4e-07 | – | 1.4e-07 | 1.3e-07 | 1.3e-07 |
| burgers | 0.001 | 5.5e-05 | 5.5e-05 | 5.5e-05 | – | 5.7e-05 | – | 5.6e-05 | 5.5e-05 | 5.6e-05 |
| burgers | 0.01 | 0.00047 | 0.00042 | 0.00047 | – | 0.00047 | – | 0.0005 | 0.0005 | 0.0005 |
| burgers | 0.05 | 0.003 | 0.003 | 0.003 | – | 0.003 | – | 0.003 | 0.003 | 0.003 |
| heat | 0.0 | 4.2e-10 | 4.4e-10 | 4.4e-10 | 4e-10 | 4e-10 | 4.9e-10 | 4.2e-10 | 4.2e-10 | 4.2e-10 |
| heat | 0.001 | 7.7e-05 | 8.5e-05 | 7e-05 | 7e-05 | 8.5e-05 | 8.5e-05 | 8.5e-05 | 7.7e-05 | 8.5e-05 |
| heat | 0.01 | 0.00051 | 0.00051 | 0.00051 | 0.00051 | 0.00051 | 0.0005 | 0.0005 | 0.00051 | 0.0005 |
| heat | 0.05 | 0.004 | 0.004 | 0.004 | 0.004 | 0.0041 | 0.0041 | 0.004 | 0.0041 | 0.004 |
| ks | 0.0 | 0.0075 | – | 0.0021 | 0.0074 | 0.0045 | – | 0.0045 | 0.0074 | 0.0075 |
| ks | 0.001 | 0.0075 | – | 0.0024 | 0.0074 | 0.0044 | – | 0.0044 | 0.0072 | 0.0075 |
| ks | 0.01 | 0.0091 | – | 0.0051 | 0.008 | 0.0077 | – | 0.0087 | 0.0089 | 0.0089 |
| ks | 0.05 | 0.015 | – | 0.0049 | 0.011 | 0.011 | – | 0.015 | 0.015 | 0.015 |
| lambda_omega | 0.0 | 1.6e-05 | – | 1.6e-05 | – | 1.6e-05 | – | 1.8e-05 | 1.7e-05 | 1.7e-05 |
| lambda_omega | 0.001 | 0.0008 | – | 0.00079 | – | 0.0008 | – | 0.00079 | 0.0008 | 0.0008 |
| lambda_omega | 0.01 | 0.0077 | – | 0.0075 | – | 0.0077 | – | 0.0077 | 0.0075 | 0.0074 |
| lambda_omega | 0.05 | 0.038 | – | 0.041 | – | 0.042 | – | 0.04 | 0.038 | 0.039 |

## Ridge warning (U2) diagnostics

```
{
 "weak/A_default": {
  "warn0_exact0": 91,
  "warn0_exact1": 1142,
  "warn1_exact0": 902,
  "warn1_exact1": 265,
  "warn1_wrong_but_alpha0_exact": 586,
  "warn0_wrong_but_alpha0_exact": 7
 },
 "weak/B2_rel1e-3": {
  "warn0_exact0": 222,
  "warn0_exact1": 601,
  "warn1_exact0": 1255,
  "warn1_exact1": 322,
  "warn1_wrong_but_alpha0_exact": 857,
  "warn0_wrong_but_alpha0_exact": 162
 },
 "weak/D_valsel": {
  "warn0_exact0": 313,
  "warn0_exact1": 847,
  "warn1_exact0": 506,
  "warn1_exact1": 681,
  "warn1_wrong_but_alpha0_exact": 275,
  "warn0_wrong_but_alpha0_exact": 112
 },
 "weak/E_fixed1e-5": {
  "warn0_exact0": 286,
  "warn0_exact1": 1623,
  "warn1_exact0": 443,
  "warn1_exact1": 48,
  "warn1_wrong_but_alpha0_exact": 216,
  "warn0_wrong_but_alpha0_exact": 77
 },
 "strong/A_default": {
  "warn0_exact0": 1115,
  "warn0_exact1": 473,
  "warn1_exact0": 718,
  "warn1_exact1": 94,
  "warn1_wrong_but_alpha0_exact": 124,
  "warn0_wrong_but_alpha0_exact": 5
 },
 "strong/E_fixed1e-5": {
  "warn0_exact0": 1498,
  "warn0_exact1": 688,
  "warn1_exact0": 214,
  "warn1_exact1": 0,
  "warn1_wrong_but_alpha0_exact": 0,
  "warn0_wrong_but_alpha0_exact": 5
 }
}
```

## Arm D selected g

```
{"0.001": 449, "1e-07": 172, "0.01": 250, "0.1": 113, "1e-05": 327, "1e-06": 307, "0.0001": 371, "1e-08": 58, "1.0": 300, "0.0": 53}
```

## Cost

```
{
 "cpu_s_jobs": 8660.236414456042,
 "cpu_s_generation": 1121.8154576744419,
 "cpu_s_weak_rows_by_system": {
  "lambda_omega": 979.6995191930328,
  "burgers": 195.61130824848078,
  "heat": 155.20079060271382,
  "ks": 225.14270591479726
 },
 "cpu_s_fit_by_arm": {
  "weak/A_default": 6.37888671644032,
  "weak/B1_rel0.05": 5.420085531426594,
  "weak/B2_rel1e-3": 5.549155298853293,
  "weak/C1_norm_phys": 4.7086521743331105,
  "weak/C1b_norm_phys_1e-3": 4.668282391736284,
  "weak/C2_norm_normalized": 4.154046509880573,
  "weak/E_fixed1e-5": 5.166831580223516,
  "weak/F_alpha0": 4.568001402774826,
  "weak/D_valsel": 46.58249151753262,
  "strong/A_default": 1689.1344707731623,
  "strong/C1_norm_phys": 1111.4145792301279,
  "strong/E_fixed1e-5": 1487.236296609277,
  "strong/F_alpha0": 1461.2912966397125
 },
 "median_fit_ms_by_arm": {
  "weak/A_default": 2.1967905340716243,
  "weak/B1_rel0.05": 1.778598059900105,
  "weak/B2_rel1e-3": 1.8880979623645544,
  "weak/C1_norm_phys": 1.5440944116562605,
  "weak/C1b_norm_phys_1e-3": 1.5925054904073477,
  "weak/C2_norm_normalized": 1.4365034876391292,
  "weak/E_fixed1e-5": 1.7178765265271068,
  "weak/F_alpha0": 1.6152390744537115,
  "weak/D_valsel": 15.79508394934237,
  "strong/A_default": 41.84755007736385,
  "strong/C1_norm_phys": 21.057569421827793,
  "strong/E_fixed1e-5": 41.129994904622436,
  "strong/F_alpha0": 40.40160309523344
 }
}
```

## Preregistered decision rule

```
{
 "per_candidate": {
  "C1_norm_phys": {
   "R1": false,
   "R2": false,
   "R3": false,
   "R4": false,
   "verdict": "not"
  },
  "B2_rel1e-3": {
   "R1": false,
   "R2": false,
   "R3": false,
   "R4": false,
   "verdict": "not"
  },
  "D_valsel": {
   "R1": true,
   "R2": false,
   "R3": true,
   "R4": false,
   "verdict": "conditional"
  }
 },
 "recommendation": "conditionally D_valsel"
}
```
