# Q-08b study (M5, separate follow-up): ridge penalty coordinates under column normalization — report

* Preregistration: `research/m5/Q08B_PROTOCOL.md` (sha256 `1261a8d6c1f4d8b607df0e7038b51fb554f8f86d0163f4076d6cedc8f999f505`)
  and frozen `experiments/m5-q08b-v1.yaml` (sha256 `c64daf6f8ab00ea60eed4aff65bbd90023bfa884f2f1ca8853a8254d6b00432c`),
  committed in `f86974eb` together with the adapter, helper, analysis script and tests, before any
  result-producing run.
* Run: `results/runs/R20261227-165916-m5-q08b-v1-q08b_study-bbad`, clean tree at `f86974eb`,
  **2016/2016 cases completed, 0 failed, 0 variant errors**, ≈ 20 min wall (16 single-thread
  jobs, 210 worker CPU-min). ≈ 380 STLSQ fits per case on average.
* Analysis: `sindy-bench/tools/q08b_analysis.py` → `results/reports/m5_q08b_study.json` and
  `results/reports/m5_q08b_study_tables.md` (all tables with CIs). Re-running it from the
  committed case records gives byte-identical JSON.
* Bulky per-case `.npz` (1.8 GB) stay on disk in the study worktree, gitignored; sha256 in
  `results/reports/m5_q08b_artifact_sha256.txt`.
* **No change to `src/sindy`, its defaults, D-0017 or the compat semantics.**

Arms (normalized design X = Θ D⁻¹, normalized threshold units, FD2, same splits and solver):
**A0** α = 0 (shared control) · **R1** α‖z‖², α = λ (current behaviour) · **R2** α‖D⁻¹z‖² =
α‖c‖², α = λ·g (g = geometric mean of ‖θ_j‖₂²). R1 and R2 tune (λ, τ) jointly over 9 λ
(1e-8 to 1 by decades) × K = P·D thresholds each (equal budgets). A0 tunes τ over K. All three
use the one-SE rule on validation blocks. 8 fresh development seeds (101–137, disjoint from
m4-q08-v1); final and hidden tests untouched.

## 1. Answer

**Expressing the ridge in original coordinates (R2) instead of normalized coordinates (R1)
makes no significant difference under joint validation tuning. Neither ridge form beats α = 0.**
None of the five primary contrasts is significant after Holm. Under the preregistered rule
(§8) the recommendation is **no change of ridge coordinates** (R1, = upstream, stays). The rule
also says the tuned ridge does not help in either coordinate system, so the evidence points to
documenting α = 0 (or tuned α) with `normalize_columns=True`, not to adopting R2. Any default
change remains a separate class-3 decision for the user.

## 2. Identity check (R2 ≡ ridge in original coordinates): passed

| check | fits | result |
|---|---|---|
| every R2 candidate vs independent original-coordinate STLSQ (ridge α‖c‖², thresholds τ/‖θ_j‖₂, augmented `lstsq`) | 373 248 | **0 support mismatches**; max relative coefficient difference **8.3e-9**; max \|DΔc\| (normalized units) 9.5e-4 |
| helper with the R1 penalty vs `sindy.STLSQ` (per-λ R1 selections) | 18 144 | max \|Δ\| = **0** (bitwise) |
| helper R2 at α = 0 vs A0 (3 thresholds per case) | 6 048 | max \|Δ\| = **0** (bitwise) |
| headline variants refitted through `sindy.SINDy` (R2 as a duck-typed optimizer) | 8 064 | max \|Δ\| = **0** |

The preregistered criterion (≤ 0.1 % support mismatches, max relative difference ≤ 1e-6,
bitwise checks exactly 0) holds. On top of this, `tests/bench/test_q08b_ridge.py` has 44 unit
tests covering random designs with column scales spread over 10⁷, the SVD-fallback path and the
original-coordinate normal equations.

## 3. Headline (equal-weight over 7 systems, 95 % stratified cluster-bootstrap CI)

| arm | exact recovery % | support F1 | forecast score (lower better) | any forecast failed % | n active |
|---|---|---|---|---|---|
| A0 (α = 0, τ tuned) | 48.1 [45.9, 50.2] | 0.788 [0.766, 0.807] | −2.205 [−2.333, −2.065] | 3.7 [2.9, 4.6] | 5.6 |
| R1 (α‖z‖², λ and τ tuned) | 47.0 [44.6, 49.3] | 0.811 [0.795, 0.825] | −2.284 [−2.398, −2.165] | 3.5 [2.6, 4.6] | 5.7 |
| R2 (α‖D⁻¹z‖², λ and τ tuned) | 45.8 [43.8, 48.0] | 0.804 [0.790, 0.818] | −2.287 [−2.395, −2.175] | 3.3 [2.4, 4.3] | 5.8 |
| R1_default (M3 config: α 0.05, τ 0.1/0.05) — reference | 0.0 [0.0, 0.0] | 0.455 [0.449, 0.461] | −1.789 [−1.977, −1.591] | 10.9 [7.6, 14.3] | 18.5 |

Forecast score = failure-aware log10 of `forecast_nrmse_h0.1` (§7 of the preregistration);
−2.28 ≈ NRMSE 0.5 % at 10 % of the test window.

### Primary contrasts (preregistered, Holm over 5; sign-flip p, 20 000 draws)

| id | metric | contrast | diff [95 % CI] | p | Holm p | reject |
|---|---|---|---|---|---|---|
| P1 | exact recovery | R2 − R1 | −1.2 pp [−2.6, +0.4] | 0.32 | 0.64 | no |
| P2 | support F1 | R2 − R1 | −0.006 [−0.013, +0.000] | 0.14 | 0.56 | no |
| P3 | forecast score | R2 − R1 | −0.003 [−0.027, +0.020] | 0.84 | 0.84 | no |
| P4 | exact recovery | R2 − A0 | −2.3 pp [−3.8, −0.8] | 0.084 | 0.42 | no |
| P5 | exact recovery | R1 − A0 | −1.1 pp [−2.3, +0.1] | 0.20 | 0.59 | no |

The P4 bootstrap interval excludes 0 but the preregistered test (stratified sign-flip on 56
clusters, Holm) does not reject. We report it as not significant, and in any case it points
against ridge.

### Recommendation under the preregistered rule (§8)

* R2 is recommended only if P1 > 0 is Holm-significant. **Not met** (P1 = −1.2 pp, n.s.).
* R1 is preferred only if P1 < 0 is Holm-significant. **Not met.**
* → **No change of ridge coordinates is supported; R1 (upstream semantics) stays.**
* Does ridge help? P4 (R2) and P5 (R1) are both negative and not significant, so **tuned ridge
  does not beat α = 0 in either coordinate system**. Together with M4 (α = 0.05 in normalized
  units is the main cause of the 0 % default recovery; R1_default is again 0.0 % here on fresh
  seeds), this favours documenting α = 0 (or α tuned together with τ) when
  `normalize_columns=True`. A change of the α default is a class-3 decision for the user, not
  made here.

## 4. Hypotheses

* **H1** (|P1| < 3 pp): **held** (−1.2 pp). The prediction that any difference concentrates at
  high noise is **only partly right**: R2 is worse on clean data (noise 0: −7.5 pp
  [−10.5, −4.6]) and slightly better at 1 % noise (+2.8 pp [−0.2, +5.8]; F1 +0.016
  [+0.005, +0.028]).
* **H2** (ridge gives ≤ a few pp over α = 0): **held**; both differences are ≤ 0. The sub-claim
  "R1 mostly selects λ ≤ 1e-4" is **not supported as stated**: R1 selected λ ≤ 1e-4 in 798/2016
  cases. The selected λ is weakly identified, though: `unbias=True` refits by least squares on the
  final support, so all λ that give the same support give the same model. The one-SE tie-break
  then picks the largest such λ. Post hoc, the selected supports equal A0's in 72.7 % (R1) and
  65.2 % (R2) of cases.
* **H3** (R2 is more scale-sensitive): **supported, exploratory**. At scaling base 10, R2 − R1 =
  −6.4 pp [−8.8, −3.7] and R2's selected λ shifts toward 1e-6..1e-8 (260 of 672 cases vs 94 at
  base 1). The R1 rates also vary with scaling, because the output scales change and τ is shared
  across outputs. "R1 invariant to input scaling at fixed λ" holds only for the design X, not
  for the selected models.
* **H4** (forecast tracks support): **consistent**. Where R2 loses exact recovery (noise 0, base
  10, n_steps × 1) its forecast score is also worse (+0.053, +0.048, +0.027). Where it gains
  (noise 1 %, base 0.1) the forecast is better (−0.069, −0.056).
* **H5** (identity): **held** (§2).

## 5. Exploratory breakdowns (exact recovery %, CIs in the tables file)

**By system** (A0 / R1 / R2; R2 − R1): oscillator 46.9 / 50.0 / 52.1 (+2.1); lorenz 44.1 / 37.2
/ 25.3 (**−11.8** [−16.0, −7.6]); van_der_pol 56.6 / 54.2 / 57.6 (+3.5); duffing 49.7 / 49.3 /
50.0 (+0.7); lotka_volterra 66.3 / 61.5 / 67.0 (+5.6); hopf 39.9 / 43.1 / 33.7 (**−9.4**
[−13.2, −5.6]); rossler 33.3 / 34.0 / 35.1 (+1.0). The two arms trade off across systems: R2
helps slightly in five systems and loses clearly on Lorenz and Hopf.

**By noise** (0, 0.1 %, 1 %, 5 %): A0 66.1, 82.5, 36.5, 7.3; R1 55.4, 84.9, 37.5, 10.3; R2 47.8,
82.9, 40.3, 12.3. On clean data any ridge hurts (A0 best by 11–18 pp). At 1–5 % noise both ridge
forms are 1–5 pp above A0.

**By sample size** (× 0.25, 1, 4): R2 − R1 = +1.0, −3.1 [−5.1, −1.2], −1.5 pp.

**By feature scaling** (base 0.1, 1, 10): R2 − R1 = +1.0, +1.8, −6.4 pp.

**Per-λ curves** (τ tuned at fixed λ): both arms decline monotonically with λ (R1 47.6 → 0.0,
R2 45.4 → 0.9 from 1e-8 to 1). At every λ ≤ 1e-2, R1 ≥ R2. No fixed λ beats A0's 48.1 %.

**Oracle pool coverage** (exact support anywhere in the pool): A0 63.3 %, R1 66.9 %, R2 66.8 %.
Ridge enlarges the pool slightly (9× the candidates), but the validation selector does not
convert this into recovery.

**Secondary**: log10 test-derivative NRMSE A0 −2.54, R1 −2.61, R2 −2.61. Mean coefficient
relative error A0 0.88, R1 0.69, R2 0.18. These means are dominated by a few outlier cases
(heavy-tailed, wide CIs), so they say little about the typical case.

## 6. Limitations

* One differentiation method (FD2), polynomial libraries, single shared τ across outputs, as M4.
* λ grid by decades (9 values). The R2 anchor g (geometric mean of squared column norms) is one
  reasonable centring; other anchors would shift the grid, but the per-λ curves show the optimum
  at the smallest λ for both arms, so the grid edge is not limiting.
* Because of the least-squares refit, λ affects the result only through the support path. The
  selected-λ distribution therefore reflects tie-breaking more than an effective ridge strength.
* 8 seeds per system; 56 clusters.

## 7. Preregistration deviations

None in design, data, budget, selection or primary analysis. Additions after seeing the results,
all descriptive: (i) the support-agreement percentages between selected arms (72.7 %, 65.2 %,
R1 = R2 in 68.8 %), computed from the gitignored `.npz` outputs; (ii) the interpretation of the
selected-λ counts given the unbiasing refit. The harness budget caps concurrency at 16 (the
dispatch allowed ≤ 24); the protocol stated 16 from the start.

## 8. Attempts log

| # | what | outcome |
|---|---|---|
| 1 | first draft launch with `max_concurrent_jobs: 24` | rejected by the harness budget check (16) before any case ran; draft set to 16 |
| 2 | draft run `R20261227-165113-m5-q08b-draft-v0-q08b_study-eaa7` (84 cases, seed 97 only, non-evidence) | mechanics only: identity 15 552 fits, 0 mismatches, max rel 3.7e-9; bitwise checks 0; 4.8 s/case. No recovery numbers computed; no design change |
| 3 | unit tests `tests/bench/test_q08b_ridge.py` (44) and `./h ci` before freezing | passed (570 passed, 1 skipped) |
| 4 | preregistration commit `f86974eb` | protocol, frozen yaml, adapter, helper, analysis, tests |
| 5 | frozen run `R20261227-165916-m5-q08b-v1-q08b_study-bbad` on the clean tree | 2016/2016 completed, no failures, no resume |
| 6 | analysis, run twice | byte-identical output |
