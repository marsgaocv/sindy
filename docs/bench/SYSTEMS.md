# SINDy-Bench system registry (M7 registry completion)

Status of every family and starting system in MASTER_PLAN §8.2. The registry is
`sindy-bench/sindy_bench/systems.py` (generator version `gen-v1`). Each registered system declares
its equations, canonical basis and true coefficients, units (all dimensionless), parameter
defaults, initial-condition sampler, domain and boundary conditions, solver and tolerances,
sampling, expected shapes, allowed tasks and known limitations. Generators are independent of
every fitter. Clean latent data (`clean_*`) is kept separate from observations (`obs_*`); fitters
see observations only.

Common conventions (all systems):

- **Seed hierarchy.** Trajectory `k` of split `s ∈ {train, valid, test}` for case seed `seed`
  draws its initial condition from `np.random.default_rng([seed, {0,1,2}[s], k])`
  (`_ic_rng`); known inputs use stream `100 + k`; observation noise uses
  `default_rng([seed, 99])`. Development seeds are `< 10000`; test seeds are drawn by the
  custodian at M9 and are not used here.
- **Noise.** `observe`: additive Gaussian, std = noise fraction × per-channel std of the clean
  training data (`channel_scale`; constant channels use `max(|mean|, 1)`), injected after
  generation on every split.
- **Shapes.** ODE / map: `(B, T, D)`; PDE (`kind="pde"`): `(B, T, *space, D)` with `grid_k`
  coordinates and `periodic` flags. Recorded `dx_*` are exact vector-field values (ODEs) or the
  exact right-hand side from spectral derivatives (PDEs), evaluator-only.
- **Canonical terms.** ODE: exponent tuples over the states (plus control columns where
  declared); Fourier `("sin", k, i)`; PDE: `("pde", f, alpha, c)` = (∏ u_j^f_j)·∂^alpha u_c
  (`alpha = ()`, `c = -1` for no derivative). PDE truths are in the basis of
  `src/sindy/pde.py` `PDELibrary` (function library × derivatives, interaction products).
- **Truth under parameter overrides.** Scoring obtains the truth from
  `systems.truth_for(name, params)` with the parameters the data were generated with
  (`evaluate.prepare` and `evaluate.prepare_pde`), never the static default-parameter record.
  Every default parameter of every system is classified: truth-neutral (`TRUTH_NEUTRAL`:
  sampling, solver, grid, member counts, IC distribution, burn-in) or a truth parameter
  (`System.truth_params`). Overriding a truth parameter recomputes the truth where the
  coefficients are the parameters (`truth_fn`: oscillator damping/omega, Lorenz sigma/rho/beta,
  Hénon a/b, burgers_small nu, Lorenz-96 F, FitzHugh–Nagumo a/b/eps/I, forced Duffing
  delta/alpha/beta; `member_truth` for burgers_pde/burgers_nu nus and lambda_omega beta/d);
  otherwise, or for an unclassified parameter, it raises `systems.TruthUnavailable` (e.g.
  `lorenz96` with `n_dim != 6`, which changes the state dimension). At the defaults the
  returned truth is the registry record itself, so every existing case scores identically.
  The scorer self-test adapter `adapters/toy_known.py` still emits the default truth and is
  only used at default parameters.

Evidence for the M7 additions: `tests/bench/test_m7_registry.py` and
`results/reports/m7_registry_verification.json` (`sindy-bench/tools/m7_registry_verify.py`,
development seed 0). Unchanged-data evidence for every pre-M7 system:
`tests/bench/data/registry_hashes_m6.json` (SHA-256 of all `generate(name, seed)` arrays at
seeds 0, 1, 7 and a noisy draw, computed from a checkout of `checkpoint/m6-verified`;
reproduced bit-for-bit after the M7 additions).

## Status by family

| Family (§8.2) | System | Registry name | Status | Tasks | Truth representable | Known limitations |
|---|---|---|---|---|---|---|
| Linear dynamics | damped linear oscillator | `oscillator` | included (M1) | discovery, forecasting, timing | yes, linear (degree 1) | exact `expm` solution; harmonic (undamped) case only via `damping` override, against which the static truth is wrong (see conventions) |
| Linear dynamics | cubic damped oscillator | `cubic_oscillator` | included (M3) | discovery, forecasting, timing | yes, degree 3 | — |
| Nonlinear oscillators | pendulum (damped) | `pendulum` | included (M3) | discovery, forecasting, timing | yes, needs Fourier `sin θ` term | polynomial-only libraries cannot represent it (missing-term case by design) |
| Nonlinear oscillators | Van der Pol (μ = 0.5) | `van_der_pol` | included (M3) | discovery, forecasting, timing | yes, degree 3 | — |
| Nonlinear oscillators | Duffing (unforced) | `duffing` | included (M3) | discovery, forecasting, timing | yes, degree 3 | — |
| Nonlinear oscillators | Hopf normal form | `hopf`, `hopf_mu` | included (M3, M5c) | discovery, forecasting (+timing for `hopf`) | yes, degree 3 (`hopf_mu`: μ as constant control column) | `hopf_mu` needs ≥ 2 distinct μ in training |
| Chaotic dynamics | Lorenz-63 | `lorenz` | included (M1) | discovery, forecasting, timing | yes, degree 2 | chaotic: use VPT for forecasts |
| Chaotic dynamics | Rössler | `rossler` | included (M3) | discovery, forecasting, timing | yes, degree 2 with constant | chaotic: use VPT |
| Chaotic dynamics | **Lorenz-96** (N = 6, F = 8) | `lorenz96` | **included (M7)** | discovery, forecasting, timing | yes, degree 2 with constant (24 terms); recomputed from F | chaotic (largest Lyapunov exponent ≈ 1); declared burn-in t_burn = 10 discarded before sampling; dimension fixed per entry — dimension studies register `lorenz96_n<N>` via `_lorenz96_system(N)` |
| Coupled dynamics | Lotka–Volterra | `lotka_volterra` | included (M3) | discovery, forecasting, timing | yes, degree 2 | positive ICs only |
| Coupled dynamics | **FitzHugh–Nagumo** | `fitzhugh_nagumo` | **included (M7)** | discovery, forecasting, timing | yes, degree 3 with constant | slow–fast: w-equation coefficients (0.08, 0.056, −0.064) are small next to O(1) v-terms, so thresholds scaled to v′ remove w′ terms; trajectories collapse onto one limit cycle (nearly 1-D sampled state space) |
| Hamiltonian | **Hénon–Heiles** | `henon_heiles` | **included (M7)** | discovery, forecasting, timing | yes, degree 2 | mixed regular/chaotic orbits at E ∈ [0.08, 0.14]; use VPT and energy drift (`henon_heiles_energy`) as the long-run physical diagnostic; generic (non-symplectic) integrators drift in energy |
| Hamiltonian | double pendulum | — | **deferred** | — | no (see below) | — |
| Discrete-time (M4, outside the §8.2 table) | Hénon map | `henon` | included (M4) | discovery, forecasting | yes, degree 2 map | the name `henon` is the map, not Hénon–Heiles |
| Controlled | known-input linear system | `forced_oscillator` | included (M4) | discovery, forecasting | yes, linear in states and u | u(t) is a known analytic input sampled with the states |
| Controlled | **forced Duffing** | `forced_duffing` | **included (M7)** | discovery, forecasting | yes, degree 3 in x plus the input term u (exponents over [x, y, u]); recomputed from delta/alpha/beta | forecasts need the known future input; narrow-band (two-frequency) excitation; cubic term weakly excited at small amplitude |
| 1D PDE | viscous Burgers | `burgers_small`, `burgers_pde`, `burgers_nu` | included (M1, M5b) | discovery (+forecasting, timing for `burgers_small`) | yes, {u u_x, u_xx}, derivative orders 1–2 | periodic domain; `burgers_nu` shared mode cannot represent three viscosities (by design) |
| 1D PDE | **Korteweg–de Vries** | `kdv` | **included (M7)** | discovery | yes, {u u_x (−6), u_xxx (−1)}, derivative orders 1 and 3 | stiff dispersive k³; FD u_xxx on noisy data poorly conditioned; soliton fields are sparse in space |
| 1D PDE | **Kuramoto–Sivashinsky** | `kuramoto_sivashinsky` | **included (M7)** | discovery | yes, {u u_x, u_xx, u_xxxx} (all −1), derivative orders 1, 2, 4 | spatio-temporally chaotic after t ≈ 20–40; u_xxxx from noisy data ill-conditioned; 128 points under-resolve u_xxxx (truth residual ≈ 2 %), hence 256 |
| 2D PDE | λ–ω reaction–diffusion | `lambda_omega` | included (M5b) | discovery | yes, cubic reaction + Laplacian | no dealiasing; verified by refinement in `tests/bench/test_m5b_pde_bench.py` (ETDRK4 order, spatial resolution) and `sindy-bench/tools/m5b_verify.py` (`results/reports/m5b_verification.json`). The registry string cites `tests/bench/test_m5b_generators.py`, which does not exist; that pre-M7 record is left unchanged |
| 2D PDE | Navier–Stokes | — | **deferred** | — | not in a local strong-form basis of observed vorticity alone | — |
| Experimental | measurement dataset | — | **deferred** | — | no truth by construction | — |

**PDE systems are discovery-only in the frozen protocol.** Public reason: the bench PDE case
path (`evaluate.prepare_pde`) has no forecasting query path at `gen-v1` — it provides clean test
fields for derivative-level scoring only, with no forecast origins, horizons, rollout outputs
or field forecast metrics (cell-weighted per-horizon error, valid prediction time) — and adding
one would change the frozen case format and scorer. PDE forecasting is therefore not evaluated
in M8/M9; every PDE row lists discovery only. Weak versus strong forms are method settings
(`sindy.weak`), not separate systems.

## Systems added at M7

### `lorenz96`
- **Equations.** x_i′ = (x_{i+1} − x_{i−2}) x_{i−1} − x_i + F, i = 0..5 (cyclic), F = 8.
- **Truth.** 4 terms per equation (x_{i+1}x_{i−1}: +1, x_{i−2}x_{i−1}: −1, x_i: −1, 1: F).
- **Generator.** DOP853, rtol = atol = 1e-12; ICs x_i = F + U(−4, 4) (same seed streams as
  before the burn-in was added), integrated for a declared burn-in `t_burn = 10` time units
  (≈ 10 Lyapunov times) with the same solver and tolerances; the state at t_burn is the first
  sample. Then dt = 0.01, 1000 samples (t ∈ [0, 9.99] after burn-in); 1 train / 1 valid / 2 test
  trajectories. `t_burn = 0` reproduces the raw ICs (tested).
- **Refinement.** Tolerance 1e-9 → 1e-12 against a 3e-14 reference, through the whole
  generator including burn-in: max deviation 7.7e-3, 6.4e-4, 6.4e-5, 5.4e-6 (≈ 10× per decade); relative
  5.1e-7 at the default tolerance — chaotic amplification of the solver error over t_burn +
  horizon = 20 time units. The sampled window alone (re-integrated from its first sample at
  the reference tolerance) deviates by 9.2e-12 relative.
- **Reference.** Implicit Radau (1e-12) over t ≤ 2: 1.4e-11. Energy budget identity
  E(t) − E(0) = ∫(F Σx − Σx²) (the quadratic term conserves Σx²/2): relative mismatch 8.1e-9
  (Simpson on samples). Fixed point x = F·1 and an independent loop formula of the vector field.
- **Truth vs generator.** max residual 2.8e-14 (|dx| up to 130); recomputed truth for F = 10
  reproduces the overridden data's vector field (residual 2.8e-14).

### `fitzhugh_nagumo`
- **Parameterisation.** FitzHugh (1961): v′ = v − v³/3 − w + I, w′ = ε(v + a − b w), with
  a = 0.7, b = 0.8, ε = 0.08, I = 0.5 (stable limit cycle, period ≈ 36).
- **Truth.** v′: {1: 0.5, v: 1, v³: −1/3, w: −1}; w′: {1: εa = 0.056, v: ε = 0.08,
  w: −εb = −0.064}.
- **Generator.** DOP853, rtol = atol = 1e-12; dt = 0.05, 4000 samples (t ∈ [0, 200));
  ICs v ~ U(−2, 2), w ~ U(−1, 1.5).
- **Refinement.** 1e-9 → 1e-12: 1.2e-7, 1.1e-8, 7.5e-10, 8.4e-11; relative 4.3e-11 at default.
- **Reference.** Radau over t ≤ 10: 1.9e-11. Unique equilibrium (v*, w*) = (−0.805, −0.131)
  from the cubic: generator rhs and declared truth vanish (≤ 2.2e-16); Jacobian trace +0.288,
  determinant +0.057 (unstable focus, consistent with the observed relaxation oscillation).
- **Truth vs generator.** 7.2e-16.

### `forced_duffing`
- **Equations.** x′ = y, y′ = −δ y − α x − β x³ + u(t), δ = 0.2, α = 1, β = 1 (the unforced
  `duffing` parameters), with the known input of `forced_oscillator`:
  u(t) = sin(1.3t + a) + 0.5 cos(2.9t + b), phases a, b ~ U(0, 2π) from stream `100 + k`
  (`_forced_u`; identical u arrays to `forced_oscillator` for the same seed — tested).
- **Truth.** Exponents over [x, y, u]: x′: {y: 1}; y′: {y: −δ, x: −α, x³: −β, u: 1}.
- **Generator.** DOP853 with the analytic u(t), rtol = atol = 1e-12; dt = 0.01, 2000 samples
  (t ∈ [0, 20)); ICs U(−1.5, 1.5)²; 2 train / 1 valid / 2 test trajectories; arrays
  `u_train/u_valid/u_test` (B, T, 1); forecasts receive `u_forecast` (known future input).
- **Refinement.** 1e-9 → 1e-12: 6.1e-9, 8.0e-10, 1.4e-10, 1.4e-11; relative 6.6e-12 at default.
- **Reference.** Radau over t ≤ 2: 4.4e-12. Energy balance E = y²/2 + αx²/2 + βx⁴/4,
  E(t) − E(0) = ∫(u y − δ y²): relative mismatch 4.8e-10.
- **Truth vs generator.** 0 (exact) on all splits; recomputed truth under (δ, α, β) =
  (0.1, 0.5, 2) reproduces the overridden vector field (residual 0).

### `henon_heiles`
- **Equations.** H = (p_x² + p_y²)/2 + (x² + y²)/2 + x²y − y³/3; x′ = p_x, y′ = p_y,
  p_x′ = −x − 2xy, p_y′ = −y − x² + y². State order [x, y, px, py].
- **Generator.** DOP853, rtol = atol = 1e-12; dt = 0.05, 2000 samples (t ∈ [0, 100));
  ICs on the x = 0 section: E ~ U(0.08, 0.14), y ~ U(−0.4, 0.5), p_y ~ U(−0.4, 0.4),
  p_x = +√(2E − p_y² − y² + 2y³/3) (rejection until p_x² > 1e-3); E < 1/6 keeps orbits bounded.
- **Refinement.** 1e-9 → 1e-12: 1.2e-7, 8.9e-9, 7.3e-10, 6.0e-11; relative 1.3e-10.
- **Reference.** Energy conserved to 4.3e-12 over t = 100 on every split (independent
  invariant); Radau over t ≤ 10: 3.7e-12.
- **Long-run diagnostic.** `systems.henon_heiles_energy(x)`.
- **Truth vs generator.** 5.6e-17.

### `kdv`
- **Equation.** u_t = −6 u u_x − u_xxx on periodic [−20, 20); derivative orders 1 and 3
  (library `derivative_order ≥ 3`; with order 2 the truth is not representable — tested).
- **Generator.** Pseudo-spectral (rfft) on 256 points, 2/3-rule dealiasing of the quadratic
  term, ETDRK4 (Kassam & Trefethen 2005) with complex full-circle contour coefficients
  (`etdrk4_coefficients_complex`, 64 points), h = 1e-3; output subsampled to 128 points;
  dt = 0.05, 101 samples (t ∈ [0, 5]); ICs: two periodised solitons (c/2) sech²(√c/2 (x − x0)),
  c ~ U(1, 2), x0 ~ U(−20, 20).
- **Refinement.** Step 2h, h, h/2 against h/4 over t = 5: 3.8e-10, 2.4e-11, 1.3e-12 (observed
  orders 4.02, 4.22); resolution 256 vs 512 on the output grid: 1.2e-13.
- **Reference.** Exact single soliton (c = 1.7) over t ∈ [0, 5]: max error 3.1e-11 (amplitude
  0.85), u_t at the final time 1.4e-9. Mass, momentum ∫u² and Hamiltonian ∫(u_x²/2 − u³) of the
  generated two-soliton field: drift 8.9e-16, 6.0e-13, 4.8e-13.
- **Truth vs generator.** Truth on the 128-point output grid (spectral derivatives) vs
  recorded u_t: relative residual 9.8e-7.

### `kuramoto_sivashinsky`
- **Equation.** u_t = −u u_x − u_xx − u_xxxx on periodic [−16π, 16π); derivative orders 1, 2
  and 4 (library `derivative_order ≥ 4`; order 3 is insufficient — tested).
- **Generator.** Pseudo-spectral on 512 points, 2/3 dealiasing, ETDRK4 h = 0.0125 (real
  operator k² − k⁴); output 256 points; dt = 0.25, 201 samples (t ∈ [0, 50]); ICs: Fourier modes
  1..4 with N(0, 1) cosine/sine amplitudes, scaled to max |u| = 1.
- **Refinement.** Step 2h, h, h/2 against h/4 over t = 50: 1.6e-5, 1.1e-6, 6.6e-8 (orders 3.87,
  4.03; chaotic amplification included; relative 3.9e-7 at default); resolution 512 vs 1024 on
  the output grid: 4.6e-13. Horizon chosen at t = 50 because the step error grows to 2e-3 by
  t = 100 at h = 0.025 (exploration, not registered).
- **Reference.** Same semi-discretization integrated by DOP853 (1e-11) on 128 points to t = 10:
  2.4e-9; spatial mean conserved to 3e-17.
- **Truth vs generator.** Relative residual 1.6e-7 on the 256-point output grid (2 % on a
  128-point grid, which is why the output grid is 256).

## Deferred families and systems (public reasons)

- **Double pendulum (Hamiltonian).** Its equations of motion are rational in trigonometric
  functions of the angle difference (θ̈ involves 1/(2 − cos²(θ1 − θ2))-type denominators), so no
  finite combination of the frozen polynomial and Fourier libraries reproduces the vector field:
  there is no unique representable truth and support recovery would be inapplicable. The
  representable form is implicit (mass matrix × accelerations), which needs SINDy-PI / implicit
  models, adapter-only by decision Q-05 (no native implicit path to score). A forecast-only entry
  would also need an angle-wrapping observation convention. The Hamiltonian family is covered by
  Hénon–Heiles; revisit if an implicit native path is approved.
- **Navier–Stokes (2D PDE).** The vorticity form ω_t = −u·∇ω + ν∆ω is non-local in ω (velocity
  from the stream function, u = ∇⊥∆⁻¹ω), so a local strong-form library over observed vorticity
  cannot represent it; a representable formulation must expose velocity channels (u, v, ω) or
  pressure, which changes the observation operator and the library size (3 channels × 2D
  derivatives × interactions). The generator and the Full-suite cost (2D fields, many
  trajectories, sweeps) are not budgeted for M8; the 2D PDE family is covered by `lambda_omega`.
  Revisit with a cost estimate for a small periodic vorticity–velocity case.
- **Experimental measurement dataset.** No candidate dataset has a verified redistribution
  licence and recorded, checksummed provenance. The only bundled upstream data
  (PySINDy `examples/data`, 101 MB) are simulation outputs, not measurements, with licence and
  provenance undocumented (FEATURE_MATRIX Q-14, docs/EXCLUSIONS.md UTL-19); decision D-0014
  approved Q-14 as "regenerate fixtures; fetch with checksums only for data whose licence is
  verified". No such verification exists in the repository, so the family is deferred rather
  than included under an unverified licence. Requirement to include: a public dataset with an
  explicit licence permitting redistribution or a reproducible fetch, a pinned checksum, units and
  repeat structure; it would be forecast-only (no truth).
