# M6.5a preregistration — model-selection mechanism (protocol m65a-selection-v1)

Status: written before any measured run. Frozen together with `experiments/m65a-selection-v1.yaml`
(`frozen: true`); the freeze commit and the SHA-256 of the yaml, adapter
(`sindy-bench/adapters/m65a_selection.py`), selectors (`sindy-bench/sindy_bench/m65a.py`), scorer
(`sindy-bench/sindy_bench/evaluate.py`, `score_m65a`) and analysis
(`sindy-bench/tools/m65a_analysis.py`) are logged as a `decision` event before the run.
Plan: docs/plans/M6.5.md §M6.5a (D-0029). Only plumbing smoke runs exist (draft v0, seeds
9301–9302: R20261228-013514 and R20261228-014840; not evidence).

## 1. Question and hypotheses
M6c found the forecasting-selected model (validation rollout error) better than the discovery-
selected model (validation derivative error) on both forecast error and support F1. Is this
caused by the validation objective (H-obj) or by the selection rule's sparsity preference
(5 % tolerance on one noise-dominated validation unit, then fewest terms; H-rule)?

## 2. Data
Fresh development seeds 6101–6120 (20). Systems (all observed): oscillator, van_der_pol, duffing,
lotka_volterra, lorenz, rossler. Noise 0, 1, 5, 10 % of the clean per-channel training scale.
480 cases. Generator splits: train = 1 trajectory, validation = 1 trajectory, test = 4
trajectories (observed only; `observed_test: true`; with the M6.5c evaluator no clean state is
visible to the adapter; clean futures evaluator-only). Forecast horizon H = 500 steps with
scoring horizons (1, 10, 100, 500); lorenz H = 2500 with (1, 50, 500, 2500). LSODA rtol = atol =
1e-8. Final and hidden tiers untouched.

## 3. One candidate table per case; selectors replayed
- T1 = the production table of `sindy.fit(train, tune=True, objective="discovery",
  validation=valid)` (121 candidates; derivative, one-step, rollout at (10, 25, 50), stability
  with 8 bootstrap refits). T3 = the same pool and training segment with the validation
  trajectory cut into 3 contiguous equal blocks of ⌊N/3⌋ samples (remainder ≤ 2 dropped), no
  bootstrap. Candidate coefficients bitwise identical between T1 and T3 (asserted).
- Every candidate is refitted on train + validation (production refit=True) and forecast from
  the test origins; forecasts saved float64 on the scoring horizons plus 100 evenly spaced steps.
- Selectors (validation data and tables only; never truth or test):

| id | criterion | rule | table |
|---|---|---|---|
| S1 production discovery | derivative | tolerance 5 % (one unit) | T1 |
| S2 production forecasting | rollout | tolerance 5 % | T1 |
| S3d / S3r | derivative / rollout | min (exact ties only) | T1 |
| S4d / S4r | derivative / rollout | 1-SE over 3 blocks | T3 |
| S5d / S5r | derivative / rollout | noise-floor SE rule (plan §M6.5a.6) | T1 |
| S7d / S7r | derivative / rollout | paired-difference SE rule (below) | T1 fits |
| S6 | — | untuned defaults, `sindy.fit` on train + validation | — |
| O-F1 / O-fc | evaluator-only oracle: max test F1 (tie → min coefficient error) / min test score | — | pool |

  Identity checks: S1 and S2 equal the production picks; T1/T3 coefficients identical; S7's
  recomputed per-sample/per-origin values reproduce T1's losses to ≤ 1e-12 relative.
- **S7 paired-difference SE rule** (added after the smoke runs; see §8). best = argmin of the
  T1 loss. For each candidate i, per validation sample k (derivative) the loss ℓ_ik = mean_j
  r_ikj² as in `select._unit_scores`; d_ik = ℓ_ik − ℓ_best,k; block means over consecutive blocks
  of ℓ = 2·reach(reference)+1 = 9 samples; SE_i = std(block means, ddof=1)/√n_blocks. Rollout:
  per origin m the production per-member rollout error e_im, d_im = e_im − e_best,m, SE over the
  origins. Eligible: mean d_i ≤ max(SE_i, 1e-8); production tie-break.

## 4. Metrics (evaluator only)
Support precision, recall, F1, exact recovery, coefficient error (relative Frobenius on the
truth support, absolute on zero truth), active term count; per-horizon capped NRMSE (cap 10),
multi-horizon score, VPT (threshold 0.5, censored at H), divergence (non-finite at any saved
step); failure rate over all eligible forecasts (failed forecasts charged 10 and never dropped);
completed-forecast errors separately; cost (fits, wall time per table, refit and selector);
oracle gaps (oracle − selector) separating pool limits (oracle F1 < 1) from selection failures.

## 5. Primary contrasts (Holm over 8, α = 0.05)
Paired by case over the noisy cells (1, 5, 10 %); per-system equal weight; 95 % CI from a cell-
stratified bootstrap over seeds; two-sided sign-flip test; failures charged.
C1 F1(S4d) − F1(S1); C2 F1(S5d) − F1(S1); C3 F1(S2) − F1(S1); C4 F1(S3d) − F1(S1);
C5 score(S4d) − score(S1); C6 score(S2) − score(S1); C7 F1(S7d) − F1(S1); C8 score(S7d) − score(S1).
Reading: H-rule is supported if a rule change at the derivative criterion (C1, C2, C4, C7) moves
F1 toward S2's and the remaining criterion gap under the same rule (secondary: S3r−S3d, S4r−S4d,
S5r−S5d, S7r−S7d) is small; H-obj if the criterion gap persists under every rule. Expected from
the smoke: C1 and C2 may be ≈ 0 because the 1-SE-over-blocks and noise-floor margins are close to
the 5 % tolerance; this is a test of those rules, not a defect.

## 6. Recommendation rule (mechanical, preregistered)
A rule R (S4d, S5d, S3d, S7d; and S2 as "use the rollout criterion for discovery") is recommended
for `objective="discovery"` only if: its primary F1 contrast vs S1 is positive and Holm-
significant; on clean cells its mean F1 is not lower than S1's by more than 0.02 and no system's
clean exact-recovery rate drops by more than 10 pp; its pooled forecast score (equal-weight mean
over all 24 cells) is not worse than S1's by more than 5 %. If several pass, all are listed and the
user chooses. Otherwise the current rule stays and the limitation is documented. No production
default changes automatically.

## 7. Secondary (descriptive)
Per-cell tables for all selectors and oracles; criterion gaps under each rule; oracle gaps; the
n_terms distributions; per-system breakdown of C1–C8; cost.

## 8. Changes before the freeze (disclosed)
1. S7 (paired-difference SE) was added after smoke run 1 showed S4d and S5d picking the same model
   as S1 in every smoke case (margins ≈ the 5 % tolerance). Smoke run 2 (S7 included) showed S7d
   differing from S1 in 9 of 12 noisy smoke cases, better on some and worse on Lorenz 5 %. Smoke
   seeds (9301, 9302) are disjoint from the v1 seeds. C7/C8 were added as primary contrasts and
   Holm extended from 6 to 8 contrasts; S4/S5 are unchanged.
2. Implementation details fixed at the adapter (deviations from the plan text, none changes a
   selector's definition): T1 is the production table itself; the T3 remainder is dropped; scoring
   horizons for systems the plan did not list follow the M6c "5 time units" rule (rossler and
   lotka_volterra H = 500); pool forecasts saved on 100 grid steps; S5r n_eff uses the best row's
   rollout member count (20); the recommendation rule's pooled score is the equal-weight mean over
   all 24 cells.
