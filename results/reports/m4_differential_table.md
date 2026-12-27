# M4 differential comparison (S6): candidate vs PySINDy 2.1.0

Protocol `experiments/m4-differential-v1.yaml` (frozen). Reference run `R20261227-124129-m4-differential-v1-reference-f27f`, candidate run `R20261227-123839-m4-differential-v1-candidate-c431`, paired diff `results/differential/R20261227-124129-m4-differential-v1-reference-f27f__vs__R20261227-123839-m4-differential-v1-candidate-c431`. Generator: `sindy-bench/tools/m4_differential_report.py`.

| preset | cases | median fit speedup (ref/cand) | range | exact recovery ref | exact recovery cand | median coef rel err ref | cand |
|---|---|---|---|---|---|---|---|
| independent | 20 | 3.57 | 1.46–3.88 | 0.92 | 0.92 | 1.08e-03 | 1.08e-03 |
| irregular | 20 | 3.96 | 1.51–4.80 | 0.85 | 0.85 | 3.64e-03 | 3.64e-03 |
| multi_shared | 20 | 2.71 | 1.43–3.52 | 0.90 | 0.90 | 2.31e-04 | 2.31e-04 |
| control | 4 | 3.60 | 3.42–3.92 | 1.00 | 1.00 | 5.78e-04 | 5.78e-04 |
| control_independent | 4 | 3.85 | 3.78–3.96 | 1.00 | 1.00 | 1.26e-03 | 1.26e-03 |
| control_irregular | 4 | 4.19 | 3.84–4.26 | 1.00 | 1.00 | 4.85e-03 | 4.85e-03 |
| discrete | 4 | 3.86 | 3.32–3.93 | 1.00 | 1.00 | 1.82e-03 | 1.82e-03 |
| discrete_independent | 4 | 4.03 | 3.76–4.63 | 1.00 | 1.00 | 2.34e-03 | 2.34e-03 |
| irregular_fd1 | 8 | 3.36 | 1.99–4.16 | 0.50 | 0.50 | 6.72e-02 | 6.72e-02 |
| multi_sr3 | 8 | 1.73 | 0.93–2.37 | 0.25 | 0.25 | 4.59e-02 | 4.59e-02 |
| tensor | 8 | 2.78 | 1.23–2.94 | 1.00 | 1.00 | 1.60e-04 | 1.60e-04 |
