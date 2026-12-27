# M4 differential comparison (S6): candidate vs PySINDy 2.1.0

Protocol `experiments/m4-differential-v1.yaml` (frozen, sha256 b923ab75…), 104 paired cases:
7 systems (oscillator, lorenz, van_der_pol, duffing, lotka_volterra, forced_oscillator, henon) ×
11 presets (multi-trajectory shared STLSQ/SR3, independent mode, irregular per-trajectory grids
with FD order 2 and 1, tensored library, controlled fit / irregular / independent, discrete map
shared / independent) × noise {0, 1%} × seeds {11, 29}. Matched libraries, thresholds,
differentiation, integrator (LSODA rtol=atol=1e-10), cubic control interpolant
(`make_interp_spline(k=3)` on both sides), float64. Independent mode is matched by one PySINDy
fit per trajectory (PySINDy has no such mode).

Runs: reference `R20261227-124129-m4-differential-v1-reference-f27f`, candidate
`R20261227-123839-m4-differential-v1-candidate-c431` (commit d592826 + compat docstring only),
paired diff `results/differential/R20261227-124129-m4-differential-v1-reference-f27f__vs__R20261227-123839-m4-differential-v1-candidate-c431/`. Draft smoke protocol `experiments/m4-differential-draft-v0.yaml` and its
runs (R20261227-1231..1235) are kept as adapter-development attempts, not evidence.

## Parity
- Classes (rtol 1e-6, atol 1e-9): **85 agree, 19 output_mismatch, 0 support or coefficient
  mismatch.** All 104 supports are identical; max coefficient difference 2.4e-11 (SR3), ≤ 6.3e-13
  for STLSQ. Derivative predictions agree to ≤ 1.9e-8.
- The 19 output mismatches are forecasts only:
  - 17 Lorenz cases (chaotic amplification of 1e-13 coefficient differences over the horizon;
    same mechanism as the M3 triage).
  - 2 forced-oscillator cases (relative difference ~1e-5 near zero crossings). Triage
    against an independent DOP853 rtol=atol=1e-13 integration of the same model and control
    spline: both sides are within 2.6–2.9e-9 of it (neither side systematically closer; script `sindy-bench/tools/m4_forced_triage.py`, output `results/reports/m4_forced_triage.txt`). Classified
    `numerical_ambiguity` (integrator tolerance), not a defect.
- **Numerical-method changes:** none needed for the M4 paths. The nonuniform FD (order 2 and 1)
  agrees with upstream to 1e-10 in derivatives, so both use the same local three-point formula.
  The Gram-path refinement (CI-5) and the margin-aware gate (D-0016) were in the candidate; in
  these cases no block was uncertain, so the SVD fallback never fired and this comparison says
  nothing about it (that is S1's job).
- **Implementation differences found while matching:** upstream `DiscreteSINDy.fit` requires a
  (meaningless) `t` argument; the compat layer makes it optional (documented). One adapter bug
  of ours (map data sent to PySINDy in PDE layout) was found in the draft run and fixed before
  freezing.

## Accuracy and time (fit time = median of 3 repeats after 1 warm-up, single-thread, 12 concurrent jobs)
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

Recovery and coefficient error are identical by construction of a matched comparison; the
speedups are implementation differences (no Python-level sklearn machinery, cached Gram, fewer
copies). `multi_sr3` is the one cell where the candidate is not faster in every case (0.93×).
Per-case rows: `results/reports/m4_differential.json`.

## Limitations (independent review m-8)
- Both adapters build the same cubic control spline, so the comparison covers the model and the
  integrator, not native vs upstream control interpolation. That equivalence (native `cubic` ==
  `interp1d(kind="cubic")`; compat `simulate` matching PySINDy to 1e-11) was checked by the
  reviewer separately, not in this protocol.
- In `independent` presets, derivative predictions and forecasts are compared for trajectory 0's
  coefficients only; coefficients of all trajectories are compared.
- The adjudication numbers depend on the reference integration (the reviewer's recomputation
  gave ref 2.01e-9 vs cand 2.61e-9 for s29, ours 2.74e-9 vs 2.61e-9): both sides are within
  ~3e-9 of the tight solution; which is closer is not meaningful.
