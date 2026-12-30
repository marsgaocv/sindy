# M8f Phase C: weak-form PDE ridge scaling — preregistration

Status: **preregistered; frozen (sha256 recorded in the commit that adds it) before any measured
run.** Study id `m8f-c`. Task: docs/reviews/M8f_PROPOSAL.md item 6 (finding U2, D-0035 (2)).
Study code: `research/m8f/m8f_c_study.py` (runner), `research/m8f/m8f_c_analysis.py` (analysis,
reusing the bootstrap / sign-flip / Holm code of `sindy-bench/tools/q08_analysis.py`). Both are
committed with this file and are part of the freeze.

**Nothing in `src/sindy` changes**, and no default, frozen protocol, frozen manifest,
`harness/adapters.yaml` or `harness/envs.yaml` is touched. Every candidate rule is implemented
inside the study script by passing explicit settings to the public `sindy.STLSQ`. Any change the
study suggests is a default change for the user to decide.

## 1. Question

STLSQ's ridge penalty α‖ξ‖² (default α = 0.05) is not scaled to the library columns. Weak-form
columns are integrals over windows; their size depends on window volume, field amplitude and the
units of x and t. The M8c tutorial found a wrong but plausible weak-form Burgers model at the
default α (U2); M8d added a warning. **Does a scale-aware choice of α improve weak-form equation
recovery over the fixed default across noise levels and feature scales, and is it scale
invariant?**

## 2. Existing evidence (summarised; details in the report)

* M5b (research/m5/M5B_PROTOCOL.md, results/reports/m5b_pde_after_review.md): with α = 1e-5,
  threshold 0.05, weak form recovered burgers_pde and lambda_omega exactly at 0, 1, 5 % noise
  (5 seeds); strong form with FD2 lost Burgers under noise. α = 1e-5 was fixed after scratch fits
  on Burgers (truth known).
* M8c U2 / M8d (results/reports/m8d_report.md, docs/pde.md): default α = 0.05 gives an empty heat
  model and a wrong Burgers model in the tutorial; the warning (α > 1 % of ‖θ_j‖² for a column
  carrying ≥ 1 % of the target) fires on both and is silent at α = 1e-5.
* Q-08 / Q-08b (ODE; D-0017, D-0021): with `normalize_columns=True` the ridge α = 0.05 in
  normalized units was the largest single cause of lost exact recovery (+23.6 pp at α = 0);
  jointly tuned ridge did not beat α = 0 in either coordinate system.
* No previous study varied PDE feature scales or compared ridge rules on PDEs.

## 3. Data (development only)

Seeds **6401–6430** (30 fresh development seeds; never ≥ 10000, never `purpose: test`, nothing
from /home/mars/sindy_private). Smoke tests on throwaway seeds 9904–9906 only. One training
field per (system, seed) (the registry's train member 0; the registry's validation and test
splits are not used).

| system | PDE (truth) | source | grid / time |
|---|---|---|---|
| burgers | u_t = −u u_x + 0.1 u_xx | registry `burgers_pde` (read-only) | periodic [−8, 8), 256 pts; dt 0.1, 101 steps |
| heat | u_t = 0.1 u_xx | study script: exact Fourier solution, modes k = 1..4, amplitudes N(0,1)/k | periodic [0, 2π), 128 pts; dt 0.05, 101 steps |
| ks | u_t = −u u_x − u_xx − u_xxxx | study script: pseudo-spectral, 2/3 dealiased, ETDRK4 (registry `etdrk4_coefficients`), h = 0.05, burn-in 40, random 4-mode IC | periodic [0, 32π), 256 pts; dt 0.5, 101 steps |
| lambda_omega | λ–ω reaction–diffusion (14 terms, M5b truth) | registry `lambda_omega` (read-only) | periodic [−10, 10)², 64²; dt 0.05, 81 steps |

KS generator check (smoke seed 9904): halving h changes the field by 2.9e-5 relative, doubling
the resolution by 4.2e-7.

**Noise:** {0, 0.1 %, 1 %, 5 %}, additive Gaussian, std = level × per-channel std of the clean
field (`systems.observe` / `channel_scale`), rng `[seed, noise index, system index, 7]`. The
same noise realization is used for every scale cell, so scale cells differ only in units.

**Feature scales** (5 cells): x → a x, t → a t, u → s u with (a, s) ∈ {base (1, 1), amp0.1
(1, 0.1), amp10 (1, 10), units0.1 (0.1, 1), units10 (10, 1)}. Truth transforms exactly: a term
of degree q in the fields with derivative order k has coefficient c · a^(k−1) · s^(1−q).
Windows are defined in grid points, so a scale change multiplies every weak column and the
target by a constant per column.

**Threshold (fixed design constant, identical in every arm):** τ = ½ · min |true coefficient|
of the case (0.05 at base scale for burgers, heat and lambda_omega; 0.5 for ks). This oracle
threshold is an experimental device that isolates the ridge; it is not a candidate rule and
makes the absolute recovery rates optimistic. It is applied in physical coefficient units except
in arm C2.

**Total:** 4 systems × 30 seeds × 4 noise × 5 scales = 2400 cases; 9 weak arms (21 600 fits) and
4 strong-form reference arms (9 600 fits).

## 4. Methods (fixed)

Weak form: `WeakPDELibrary(function_library=Polynomial(q_max, no bias), derivative_order, ...,
n_windows=200, window=W, p=4, seed=0)`, trapezoid quadrature with moment correction (package).

| system | function library | derivative order | bias | interactions | P per eq | window (t, space…) |
|---|---|---|---|---|---|---|
| burgers | Polynomial(3) | 2 | no | yes | 11 | (31, 51) |
| heat | Polynomial(3) | 2 | no | yes | 11 | (31, 25) |
| ks | Polynomial(2) | 4 | no | yes | 14 | (21, 41) |
| lambda_omega | Polynomial(3) on (u, v) | 2 | yes | no | 20 | (21, 17, 17) |

STLSQ: threshold τ, max_iter 20, unbias=True (package defaults otherwise). Weak rows are formed
once per case with the public `WeakPDELibrary.weak_rows`; each arm calls the public
`STLSQ(...).fit(Θ, Y)` on those rows. This equals `sindy.fit` with the same library and
optimizer (shared mode, one trajectory); the runner checks it on arm A at base scale for every
(system, seed, noise) (`identity_maxdiff`; expected 0).

### Arms (weak form)

Let m = median_j ‖θ_j‖₂² over the columns of the training weak library Θ (all equations share Θ).

| arm | rule | role |
|---|---|---|
| A_default | α = 0.05 (current default) | baseline |
| B1_rel0.05 | α = 0.05 · m | relative scalar α (same number as the default) |
| **B2_rel1e-3** | **α = 1e-3 · m** | **candidate: relative scalar α, 10× below the warning bound for the median column** |
| **C1_norm_phys** | **normalize_columns=True, α = 0.05, threshold_units="physical"** (≡ per-column α_j = 0.05 ‖θ_j‖², exactly invariant to per-column scaling) | **candidate: existing option** |
| C1b_norm_phys_1e-3 | normalize_columns=True, α = 1e-3, threshold_units="physical" | secondary |
| C2_norm_normalized | normalize_columns=True, α = 0.05, threshold_units="normalized" (τ acts on ξ_j ‖θ_j‖) | secondary |
| **D_valsel** | **validation-selected α**: split the field in time into a fit block (first n_fit steps: 61, 61, 61, 49) and a held-out block (the rest); weak rows within each block (200 / 100 windows, no window crosses the boundary); for g ∈ {0, 1e-8, 1e-7, …, 1e-1, 1}, fit STLSQ(τ, α = g · m_fit) on the fit block and score the relative weak residual ‖Y_v − Θ_v Ξ‖²_F / ‖Y_v‖²_F on the held-out block; choose the largest g whose score ≤ min · (1 + 1e-6); refit on the full field with α = g* · m. No truth is used. | **candidate** |
| E_fixed1e-5 | α = 1e-5 (guide value, tuned on Burgers truth) | reference, not a candidate |
| F_alpha0 | α = 0 | reference (Q-08b control) |

Strong form (reference only, cheap): `sindy.fit` with `PDELibrary` (same function library and
derivative order; FD order 2 in space, wrapped periodic stencils; default FD2 in time) and arms
A, C1, E, F.

## 5. Metrics (per case and arm)

Support over all equations: TP, FP, FN; **exact recovery** (FP = FN = 0); precision, recall, F1;
coefficient relative error per true term |ĉ − c| / |c| (ĉ = 0 if missed) → mean and max;
number of terms; status (a failure — exception or non-finite coefficients — counts as no exact
recovery, F1 0, coefficient error 1); the U2 warning criterion (package `_ridge_ratios`, read-only)
for unnormalized arms; α used; arm D's selected g and validation scores; wall times.

## 6. Statistics

Statistical unit: case (system, seed, noise, scale); cluster = (system, seed). Per cluster, the
mean over its 20 cells; overall estimate = equal-weight mean over systems of per-system cluster
means. 95 % percentile CIs: stratified cluster bootstrap (seeds resampled within system, 10 000
replicates); p-values: two-sided sign-flip permutation on paired cluster differences (20 000
draws), analysis rng seed 20261230.

**Primary family (exact recovery, weak form; Holm–Bonferroni at 0.05):**
P1 C1 − A; P2 B2 − A; P3 D − A; P4 C1 − E; P5 D − E.
Secondary (no multiplicity correction, descriptive): S1 F − A, S2 C1b − A, S3 B1 − A, S4 C2 − A,
S5 B2 − E, S6 D − F, S7 C1b − F, S8 E − F; the same contrasts on F1 and mean coefficient error.

**Scale invariance:** per (system, seed, noise, arm), 1 if the support is identical in all 5
scale cells; per-cluster mean over noise; estimates, CIs and contrasts as above (C1 − A, B2 − A,
D − A, F − A, C1b − A). Also the fraction recovered exactly at all 5 scales.

Descriptive: exact recovery by system × noise and system × scale for all arms (weak and strong),
median max coefficient error among exact recoveries, U2-warning 2×2 tables (warning vs exact;
and how many wrong-and-warned cases α = 0 recovers), arm D's selected g, costs.

## 7. Decision rule (stated in advance)

For each candidate X ∈ {C1, B2, D}:
* R1: X − A on exact recovery is positive and Holm-rejected (P1, P2, P3).
* R2: the lower 95 % CI bound of X − E is ≥ −5 pp (P4, S5, P5): not materially worse than the
  guide's truth-tuned α.
* R3: no system has a per-system mean X − A below −10 pp.
* R4: X's support-invariance rate is ≥ A's (point estimates).

**Adopt** X (recommend it as the PDE default for the user's decision) if R1–R4 hold; if several
qualify, prefer C1 (existing option, no new parameter), then B2, then D (costliest).
**Conditionally** if R1 holds but R2, R3 or R4 fails: recommend X as documented guidance or an
opt-in, not a default. **Not** if no candidate meets R1: keep the default and the warning and
improve the guidance. Secondary and reference arms (B1, C1b, C2, E, F) cannot yield "adopt"; if
one clearly dominates (CI of its contrast with A above 0 and R2–R4 met), the report flags it for
a future confirmatory preregistered comparison. The recommended wording of the PDE ridge
warning follows from the warning diagnostics and the result.

## 8. Execution, records, deviations

* Run: `python research/m8f/m8f_c_study.py run --seeds 6401-6430 --workers 16 --out
  research/m8f/runs/<run id>`; CPU only, 16 worker processes, one BLAS thread each. Output:
  `manifest.json` (commit, dirty flag, protocol and script sha256, host, versions, timing) and
  `cases.jsonl.gz` (every case and arm, including failures) with its sha256. Committed if small
  (< 5 MB), otherwise kept out of git with checksums.
* **Deviation from the `./h` rule (AGENTS.md):** registering a new adapter would require editing
  `harness/adapters.yaml`, which this task forbids. The study therefore runs as a standalone
  script with its own run directory and manifest; it is CPU-only, unsandboxed but reads no
  private data. Recorded here and in the report.
* Every measured run is kept, including failed or interrupted ones; any deviation from this
  protocol is recorded as a dated amendment at the end of this file.
* **Smoke disclosure:** the arms, systems, windows and the D procedure were fixed before any
  smoke fit. Scratch pilot calls on seeds 9904/9905 (single jobs, output not kept) found one
  runner bug (λ–ω strong-form term names: `feature_names` not passed to `sindy.fit`), fixed
  before the recorded smoke run `research/m8f/runs/smoke-1` (seeds 9904–9906, all systems),
  which was used only to check the pipeline end to end and to estimate cost (≈ 490 CPU-s for 3
  seeds → ≈ 1.4 CPU-hours for 30). The smoke results were seen (they favour α = 0 and disfavour
  C1); no arm, constant or rule was changed after seeing them.
* Expected cost: about 1.5 CPU-hours, < 15 minutes wall time on 16 processes.

## Amendments

(none)
