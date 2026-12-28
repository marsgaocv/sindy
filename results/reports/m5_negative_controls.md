# M5 negative controls

Revision `579f38fdf6`. Oracles: `sindy-bench/oracles/m5_oracles.py` (closed-form answers only: exact stencil symbols, polynomial exactness, band-limited spectra, analytic advection–diffusion solutions, Gauss–Legendre window integrals, lstsq / ridge / KKT solved independently, analytic prox operators, exact bag statistics). Each defect is a one-line patch to a temporary copy of `src/sindy`; generator `sindy-bench/tools/negative_controls_m5.py`.

Baseline (unmodified package): 29/29 oracles pass — specificity OK.

| oracle | baseline value | tol | checks |
|---|---|---|---|
| `fd_periodic_symbol` | 5.07e-15 | 1e-11 | periodic FD (orders 2, 4; d = 1, 2) on sin(kx + φ)·q(y): equals the exact stencil symbol at every point (wrap-around), along the x axis, with spacing h |
| `fd_nonperiodic_poly` | 8.05e-13 | 1e-10 | non-periodic FD on a non-uniform axis (y): exact on polynomials (order 2 on quadratics, order 4 on quartics, d = 1, 2, one-sided boundaries included) |
| `fd_uniform_spacing` | 3.58e-14 | 1e-10 | non-periodic FD on a uniform axis with h = 0.37: exact on quartics (order 4) and quadratics (order 2), 1-D grid and array_axis=0 |
| `fd_mixed_partial` | 6.93e-15 | 1e-10 | mixed derivative ∂x∂y via partial((1, 1)) on sin(kx + φ)·q(y): symbol × q'(y) |
| `spectral_bandlimited` | 4.71e-15 | 1e-10 | spectral d = 1, 2, 3 of a band-limited field (modes 0..15 and the Nyquist cos, n = 32, length 2π·1.3): exact derivatives at the grid points |
| `grid_metadata` | 0 | 1e-14 | Grid.uniform coordinates, spacing, period and cell weights (trapezoid / h): closed form |
| `canonical_layout` | 0 | 0e+00 | to_canonical: 'xtc' and 'btyxc' layouts reorder exactly as explicit transposes |
| `pde_library_columns_1d` | 1.53e-14 | 1e-11 | PDELibrary 1-D spectral, Polynomial(2) + bias, derivative order 2: exact columns [1, u, u², u_x, u_xx, u u_x, u² u_x, u u_xx, u² u_xx] and names |
| `pde_library_columns_2d` | 4.25e-15 | 1e-10 | PDELibrary 2-D, two channels (u, v), Polynomial(1), order 1, FD order 2: columns and names in the documented order (α in product order: y then x; channel inner; products by (α, channel) then f) |
| `pde_exact_advdiff_xdot` | 3.33e-16 | 1e-09 | strong form, exact advection–diffusion field (non-uniform x, FD order 4), exact x_dot: coefficients [1, u, u_x, u_xx] = [0, 0, -c, ν] |
| `pde_exact_advdiff_timefd` | 2.79e-13 | 1e-08 | strong form, same field, time derivative by FD order 4 (exact on cubics in t): coefficients [0, 0, -c, ν]; predict_derivative equals the analytic u_t |
| `pde_exact_advdiff_spectral` | 2.22e-16 | 1e-09 | strong form, spectral, periodic two-mode advection–diffusion Σ a_k e^(-νk²t) sin(k(x - ct)), exact x_dot: coefficients [0, 0, -c, ν] |
| `pde_coordinate_scaling` | 1.33e-15 | 1e-09 | coordinate scaling (docs/pde.md): x -> 2x scales the u_x coefficient by 2 and u_xx by 4 (exact fields) |
| `pde_shared_two_fields` | 4.16e-15 | 1e-09 | mode='shared', two different exact fields of the same PDE: coefficients exact |
| `pde_independent_lstsq` | 2.97e-13 | 1e-08 | mode='independent' on two fields of different PDEs with noisy x_dot, threshold 0: coefficients i equal numpy lstsq on trajectory i's analytic columns |
| `pde_shared_support_lstsq` | 1.05e-14 | 1e-08 | mode='shared_support' (threshold 0.05) on the same pair: common support {u_x, u_xx}; coefficients equal per-trajectory lstsq on that support |
| `weak_integrals_analytic` | 7.69e-08 | 1e-06 | weak rows vs analytic integrals on the reported windows: target -∫u ∂_tφ = ∫u_t φ, columns ∫θφ for [1, u, u_x, u_xx, u u_x, u u_xx] (integration by parts, conservative and semi-weak forms) |
| `weak_exact_advdiff` | 1.48e-08 | 1e-06 | weak form fit on an exact advection–diffusion field: coefficients [1, u, u_x, u_xx] = [0, 0, -c, ν] (quadrature error only) |
| `weak_windows_within_trajectory` | 4.17e-08 | 1e-06 | weak form, two trajectories of different lengths (81 and 51 samples): every window lies inside its own trajectory and grid; shared coefficients exact |
| `csr3_kkt` | 2.44e-14 | 1e-09 | ConstrainedSR3 (lam = 0) = equality-constrained least squares from an independently assembled KKT system; feature and target order, with and without normalize_columns; C vec(Ξ) = d to 1e-10 |
| `csr3_constraint_satisfied` | 4.86e-16 | 1e-10 | ConstrainedSR3 with lam > 0 (l0) inside SINDy: returned Ξ satisfies C vec(Ξ) = d (independently computed residual) |
| `weighted_l1_prox` | 3.97e-15 | 1e-12 | weighted_l1 SR3 step: w = sign(ξ)·max(|ξ| - lam·nu·W, 0) elementwise, ξ = (ΘᵀΘ + I/nu)⁻¹ΘᵀY solved here; W from 0 to 3|ξ|/(lam·nu) |
| `weighted_l0_prox` | 2.56e-15 | 1e-12 | weighted_l0 SR3 step: w = ξ·[|ξ| > sqrt(2·lam·nu·W)] elementwise |
| `weighted_l2_prox` | 3.87e-15 | 1e-12 | weighted_l2 SR3 step: w = ξ / (1 + 2·lam·nu·W) elementwise |
| `stlsq_sparse_ind` | 5.33e-16 | 1e-10 | STLSQ sparse_ind=(2, 3, 4), threshold 0.5: columns 0, 1 kept although small; Ξ = lstsq on {0, 1, 3}; with unbias=False, alpha=0.1: ridge on column 3 only (closed form) |
| `ensemble_stratified_shared` | 0 | 0e+00 | Ensemble bagging, shared mode, trajectory-distinguishable fixture (targets 0 on a 10-row trajectory, 1 on a 50-row one, constant library, n_subset 30): every model is the mean of a stratified bag = 25/30 exactly |
| `ensemble_independent_no_mixing` | 0 | 0e+00 | Ensemble bagging, independent mode, same fixture: every model of trajectory 0 is exactly 0 and of trajectory 1 exactly 1 (no row from the other trajectory) |
| `parameterized_product` | 0 | 1e-14 | parameterized(Polynomial(2), Polynomial(1), 2 states, 2 parameters): 18 columns = exact products (parameter term outer) and names '<param> <feature>' |
| `parameterized_fit` | 0 | 1e-09 | parameterized model, x' = μ1·x0 - μ2·x1 (and x1' = -x0) on three parameter values with exact x_dot: coefficients exact |

| defect | file | what | detected | oracles failing |
|---|---|---|---|---|
| `pde-dx-scale` | pde.py | non-periodic FD x1.01 (the upstream replay control the replay tests missed) | yes | fd_mixed_partial, fd_nonperiodic_poly, fd_uniform_spacing, pde_coordinate_scaling, pde_exact_advdiff_timefd, pde_exact_advdiff_xdot, pde_independent_lstsq, pde_library_columns_2d, pde_shared_support_lstsq, pde_shared_two_fields, weak_integrals_analytic |
| `pde-periodic-fd-scale` | pde.py | periodic FD x1.01 | yes | fd_mixed_partial, fd_periodic_symbol, pde_library_columns_2d |
| `pde-periodic-wrap-disabled` | pde.py | periodic axes fall back to one-sided boundary stencils | yes | fd_mixed_partial, fd_periodic_symbol, pde_library_columns_2d |
| `pde-periodic-spacing-power` | pde.py | periodic stencil scaled by h instead of h^d | yes | fd_periodic_symbol |
| `pde-spacing-ignored` | pde.py | uniform non-periodic axis differentiated with unit spacing | yes | fd_uniform_spacing, weak_integrals_analytic |
| `pde-wrong-axis` | pde.py | library derivative taken along the mirrored axis | yes | pde_library_columns_2d |
| `spectral-wavenumber-shift` | pde.py | spectral wavenumbers off by one | yes | pde_exact_advdiff_spectral, pde_library_columns_1d, spectral_bandlimited |
| `spectral-nyquist-even` | pde.py | Nyquist mode zeroed for even instead of odd derivatives | yes | spectral_bandlimited |
| `grid-uniform-spacing` | pde.py | Grid.uniform ignores the spacing | yes | grid_metadata |
| `pde-term-name-order` | pde.py | interaction names in a different order than the columns | yes | pde_library_columns_1d, pde_library_columns_2d |
| `pde-interaction-column-order` | pde.py | interaction columns in a different order than the names | yes | pde_library_columns_1d, pde_library_columns_2d |
| `pde-fields-swapped` | pde.py | field trajectories handed to the optimizer in reverse order | yes | pde_independent_lstsq, pde_shared_support_lstsq |
| `weak-target-sign` | weak.py | weak target +∫u ∂_tφ instead of -∫u ∂_tφ | yes | weak_exact_advdiff, weak_integrals_analytic, weak_windows_within_trajectory |
| `weak-ibp-sign` | weak.py | integration by parts loses (-1)^|α| | yes | weak_exact_advdiff, weak_integrals_analytic, weak_windows_within_trajectory |
| `weak-conservative-factor` | weak.py | conservative form u^a u_x with factor 1/a instead of 1/(a+1) | yes | weak_integrals_analytic |
| `weak-bump-chain-rule` | weak.py | test-function derivative chain rule factor not raised to m | yes | weak_exact_advdiff, weak_integrals_analytic, weak_windows_within_trajectory |
| `weak-window-overrun` | weak.py | windows may start too late and run past the trajectory end | yes | weak_exact_advdiff, weak_integrals_analytic, weak_windows_within_trajectory |
| `weak-windows-cross-trajectories` | pde.py | weak windows drawn on the concatenated trajectories | yes | weak_windows_within_trajectory |
| `csr3-drop-constraint-row` | optimizers.py | ConstrainedSR3 silently drops the last constraint | yes | csr3_constraint_satisfied, csr3_kkt |
| `csr3-target-order` | optimizers.py | target-order constraints permuted the wrong way | yes | csr3_kkt |
| `csr3-kkt-sign` | optimizers.py | sign error in the KKT multiplier | yes | csr3_constraint_satisfied, csr3_kkt |
| `weighted-prox-mean-weight` | optimizers.py | weighted regularizer uses the mean weight | yes | weighted_l0_prox, weighted_l1_prox, weighted_l2_prox |
| `weighted-l0-threshold` | optimizers.py | l0 prox threshold sqrt(w) instead of sqrt(2w) | yes | weighted_l0_prox |
| `sparse-ind-thresholds-all` | optimizers.py | STLSQ sparse_ind thresholds every column | yes | stlsq_sparse_ind |
| `sparse-ind-ridge-all` | optimizers.py | ridge also penalizes the always-kept columns | yes | stlsq_sparse_ind |
| `ensemble-pooled-rows` | model.py | shared-mode ensemble bags drawn from the pooled rows | yes | ensemble_stratified_shared |
| `ensemble-equal-allocation` | ensemble.py | bag rows split equally instead of proportionally | yes | ensemble_stratified_shared |
| `parameterized-drop-cross` | libraries.py | parameterized library drops the last state's cross terms | yes | parameterized_fit, parameterized_product |

Defects detected: 28/28. All defects detected: True.

Notes.

* `pde-dx-scale` is the upstream-replay control that the replayed upstream tests did not detect; here it fails every oracle that uses a non-periodic finite difference.
* Weak-form tolerances: the package integrates with the composite trapezoid rule on the window points, whose error on ∫u ∂^m φ falls like h^(2(p-m)) (measured with p = 4 on 21-point windows: 2.7e-3 on the u_xx column, O(h⁴) under refinement). The weak oracles therefore use p = 8 on 41-point windows (quadrature error < 1e-7) and compare with Gauss–Legendre integrals of the analytic integrand. This is an accuracy property of the documented quadrature, not a defect.
* A defect counts as detected when an oracle exceeds its tolerance or raises (`weak-window-overrun` raises IndexError when the package reports window extents past the end of the trajectory).

## M4 controls on the current code

`negative_controls_m4.py` (frozen, unchanged): 14/14 M4 oracles pass on the unmodified package; 15/15 M4 defects applied and detected (exit code 0).
