# M5 report errata (independent review, research/upstream/reviews/M5.md)

Generated reports (`m5_q08b_study.md`, `m5a_batched.md`) are kept byte-reproducible from their
run records and are not edited. Corrections to their text are recorded here. Every
correction below leaves the preregistered decision (D-0021, D-0022) unchanged.

## E-1 (M5-R2) Q-08b: the R2 λ grid is not scale-appropriate in one cell

`m5_q08b_study.md` §6 says "the per-λ curves show the optimum at the smallest λ for both arms,
so the grid edge is not limiting". **That sentence is withdrawn.** An optimum at the grid edge
means the edge may be limiting.

- R2's effective normalized penalty is λ·g/‖θ_j‖². For Lorenz at state-scale base 10 it is still
  about 2.5e-2 at the grid floor λ = 1e-8 (median, smallest-norm column, reviewer's audit). R2
  selects the floor in 46/96 of those cases.
- Exact recovery by cell, recomputed by the lead with `q08b_analysis.headline_values` on
  R20261227-165916-m5-q08b-v1-q08b_study-bbad (reviewer probe `lor.py`; matches the reviewer):

| system / base | A0 | R1 | R2 |
|---|---|---|---|
| lorenz / 10 | 47.9 % | 43.8 % | **1.0 %** |
| lorenz / 1 | 40.6 % | 29.2 % | 32.3 % |
| lorenz / 0.1 | 43.8 % | 38.5 % | 42.7 % |
| hopf / 0.1 | 37.5 % | 41.7 % | 22.9 % |

- Leaving out the lorenz/base-10 cell, R2 − R1 goes from −1.2 to **+1.0 pp**, and R2 − A0
  from −2.3 to **−0.27 pp** (equal-weight cluster means, same estimator as the report).
- The report's §5 and H3 attribute the Lorenz loss to the penalty coordinates. The loss is
  at least partly a grid-range artifact of R2 in this cell, so "R2 is worse than R1" is not
  supported as a coordinate effect. The dispatch's "scale-appropriate ranges" requirement is
  only partly met.
- Test power: the preregistered paired sign-flip test is procedurally correct, but it has low
  power against effects that are consistent across strata. A stratified t-test gives p ≈ 0.007
  (reviewer). This is why the bootstrap CI [−3.8, −0.8] pp excludes 0 while the test does not
  reject. The protocol's decision rule uses the test, so the decision stands.
- **Decision unchanged** (D-0021: no default or compat change). A follow-up, if ever wanted,
  would anchor R2's λ grid per column, as an `m5-q08b-v2` frozen protocol. It is not run in M5.

## E-2 (M5-R10) M5a: the report describes code that was removed

`m5a_batched.md` (header, §5 unit tests, §7 decision) says that the batched code, the private
switch `_BATCHED` and `tests/sindy/test_m5a_batched.py` (59 tests) remain in the tree. After
the report was generated, commit 66f034eb removed them from `src/` and `tests/` (D-0022). The
code is preserved at commit 7698454d and as `research/attempts/m5a-batched-path.patch`. The patch re-adds the
batched path on top of 66f034eb (checked with `git apply --check`; nit n-6). It does not apply
to e201ed57, which already contains the path.

**Deviation from the preregistration.** M5A_PROTOCOL §7 says a P2 failure keeps the scalar path
as the default and the batched path "behind the private switch". Removing the batched path is
a departure from that consequence. It was made for simplicity (no untested dual path in the
package, plan principle against code for unvalidated gains). It is recorded here and in D-0022
as a protocol deviation. It does not change any measurement or the P1/P2/P3 verdicts.

## E-3 (M5-R11) M5a: speed-up range and the replication sentence

- D-0022 and the report's summary state "1.2–1.65× at B ≥ 128". The measured medians also
  include **0.69× (ns, B = 1024) and 0.81× (mx, B = 1024)** in the primary run. The report
  explains these as cells run under interference. The correct range of the primary medians at
  B ≥ 128 is 0.69–1.65×.
- §7 says "The replication agrees: only wc passes". That is false: in the replication, wc/B1024
  has a minimum pair of 0.94, below the 1.3 bound. **No class passes P2 in the replication.**

## E-4 (M5-R12) Q-08b: draft-run disclosure

Q08B_PROTOCOL §9 says that no recovery, F1 or forecast numbers of the draft run
R20261227-165113-m5-q08b-draft-v0-q08b_study-eaa7 were computed. The harness evaluator does
compute and store them in every case JSON (the `metrics` block), so they exist in the committed
draft case files. The correct statement: the lead did not look at or aggregate them before the
freeze. The analysis script ran on the draft only as a mechanics check, and its output was
discarded. Nothing in the git history contradicts that, but it cannot be proven from the
records. The protocol was frozen (f86974eb) 7 s before the measured run, and the frozen file
was not modified afterwards (verified by the reviewer).

## E-5 (nit n-5) Controls guide wording

`docs/guide/controls.md` said an off-grid jump under `rk4` "integrates a single value" with "a
first-order local error". It now says the step integrates the hold evaluated at the step
midpoint (`controls.held_on`) and makes an O(h·Δu) error per jump, which is first order
globally. The guide is corrected in place.

## E-6 (M5-R6) Paired regressions predate the M5c optimizer changes

`m5_paired_regressions.md` was produced at 4c2c6675, before 5b30f068 changed `_stlsq`
(sparse_ind), SR3 (weights, KKT step) and model.py. It is re-run at the M5 review-fix commit.
See the addendum in that file.

## E-7 (re-review N-4) M5b report: H4 explanation and runtime

- `m5b_pde.md` explains the candidate's lower weak-form error relative to PySINDy by "trapezoid
  quadrature". After the M5-R1 fix the candidate uses a moment-corrected trapezoid rule. The
  candidate's clean weak coefficient relative error improved by about three orders of magnitude
  (burgers_pde 2.3e-5 → 4.3e-8, burgers_nu/independent 2.3e-5 → 2.8e-8, λ–ω 1.6e-4 → 1.3e-6;
  re-review, from the 799c run). The preregistered H1–H4 verdicts are unchanged: the recovery
  columns are identical and PySINDy parity is ≤ 1.96e-3 ≤ 0.05.
- Runtime: the 799c re-run (with the first M5-R1 fix) made weak fits 6–17× slower (F-0017, N-2).
  The runtime figures in `m5b_pde_after_review.md` are therefore not representative. The
  final re-run after the caching fix is reported in `m5b_pde_final.md`.
- The note in `negative_controls_m5.py` about trapezoid tolerances is updated in the tool.
