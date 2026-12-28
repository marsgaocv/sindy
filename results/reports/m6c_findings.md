# M6c pilot: findings (discovery- vs forecasting-selected models)

- **Run:** R20261227-230132-m6c-pilot-v1-m6c_pilot-6a55. All 180 cases completed; none failed.
- **Preregistration:** research/m6/M6C_PROTOCOL.md, frozen at 075e2261.
- **Preregistered analysis:** results/reports/m6c_pilot.md and .json.
- **Exploratory, post hoc analyses** (labelled as such in the files):
  results/reports/m6c_criterion_validity.json and results/reports/m6c_rule_check.txt.
- **Data:** development data only (seeds 6001–6010, the generator's test split). The M9 final
  and hidden tiers were not touched.
- **Scope of every statement below:** one development pilot, 10 seeds, 4 systems (plus 2
  partially observed views), one sample size per system and noise levels 0 / 1 / 5 %. Pool-candidate forecasts were
  stored as float32 (≤ 1e-8 absolute); this affects only the post hoc oracle in clean cells
  (review n-6, disclosure added after re-review n-14).

## Corrections after the independent review (research/upstream/reviews/M6.md)

The first version of this file (commit 6a36421b) contained errors. This version corrects them;
the numbers come from results/reports/m6c_pilot.json and the case files.

- **M6-R1.** The clean-data same-model rate is 100 % in 3 of 4 clean cells, not in all 4. In
  Van der Pol 0 % it is 50 % and the verdict is "rejected". The SD score there is 1.8e-5, not
  "about 1e-8".
- **M6-R2.** Every cell in which selection is worse than the defaults is now listed (§2).
  - The noisy-Lorenz claim is restricted to 5 %.
  - The noisy-cell caveat is added to P3a.
  - "Underfits at noise ≥ 1 %" is corrected: the underfit is clear at 5 %, and at 1 % it occurs
    only on the oscillator.
- **M6-R13.** Criterion-validity ranges, cost and latency ranges, and two context statements are
  corrected (§3–§5).
- **M6-R14.** The post hoc artefacts now carry an in-file "exploratory" label.

## 1. Primary contrasts (preregistered)

Pooled over the 12 full-observation cells (4 systems × 3 noise levels); cell-stratified
bootstrap over 10 seeds, two-sided sign-flip test, Holm over 4 contrasts.

| id | contrast | estimate | 95 % CI | p (Holm) | reading |
|---|---|---|---|---|---|
| P1 | forecast score SD − SF | +0.043 | [0.025, 0.065] | 0.0002 | the forecasting pick forecasts better |
| P2 | support F1 SD − SF | −0.069 | [−0.086, −0.054] | 0.0002 | the forecasting pick **also** recovers support better |
| P3a | support F1 SD − D0 | +0.093 | [0.071, 0.113] | 0.0002 | discovery selection beats the defaults on support *on average*, but the gain comes from the clean cells; under noise SD has lower F1 than D0 in 4 of 8 cells (§2) |
| P3b | forecast score D0 − SF | +0.050 | [−0.026, 0.112] | 0.27 | no significant forecasting gain over the defaults overall |

**Answer to Q1 in this pilot.**
- The model chosen with `objective="discovery"` is often *not* the best forecaster (P1).
- The discovery pick is not the best at discovery either: on average the forecasting pick has
  the higher support F1 (P2 < 0, opposite to the preregistered alternative). There is no
  trade-off in which each objective wins on its own metric.
- Under noise, the derivative-error criterion combined with the preregistered tolerance rule is
  dominated on both metrics by the rollout criterion with the same rule.
- On clean data the two objectives choose the same model in 3 of 4 systems (same-model rate
  100 %). In Van der Pol they agree in half of the seeds. There SD has F1 1.0 like SF, and score
  1.8e-5 against SF's 2.6e-8.

**Per-cell verdicts (preregistered rule):**
- **supported** in 5 cells: clean Duffing, Lorenz and oscillator; Duffing 1 %; Van der Pol 1 %.
- **rejected** in 4 cells: Duffing 5 %, oscillator 1 %, Van der Pol 5 % and Van der Pol 0 %.
- **inconclusive** in 3 cells: Lorenz 1 %, Lorenz 5 % and oscillator 5 %.

The Van der Pol 0 % rejection is real in direction: the objectives disagree in 5 of 10 seeds,
and SF forecasts better in each. It is negligible in size: the absolute difference is 1.8e-5
NRMSE, and both picks have the exact support. The relative rule fires because both scores are
tiny. The equivalence margin is 5 % of 2.6e-8, which is below the integration tolerance, so the
equivalence branch cannot be met. The rule is applied as frozen.

## 2. Selected vs default (Q2)

Arm means over 10 seeds. Score = mean capped NRMSE over horizons; lower is better.

| cell | D0 score | SD score | SF score | D0 F1 | SD F1 | SF F1 | selection worse than default |
|---|---|---|---|---|---|---|---|
| duffing 0 | 0.248 | 8e-8 | 8e-8 | 0.78 | 1.00 | 1.00 | — |
| duffing 1 % | 0.250 | 0.025 | 0.0087 | 0.78 | 0.97 | 1.00 | — |
| duffing 5 % | 0.268 | 0.357 | 0.205 | 0.78 | 0.70 | 0.84 | SD score, SD F1 |
| lorenz 0 | 0.033 | 2e-5 | 2e-5 | 1.00 | 1.00 | 1.00 | — |
| lorenz 1 % | 0.422 | 0.403 | 0.367 | 0.95 | 0.98 | 0.99 | — |
| lorenz 5 % | 0.634 | 1.25 | 1.19 | 0.86 | 0.87 | 0.87 | SD score, SF score |
| oscillator 0 | 0.184 | 6e-8 | 6e-8 | 0.67 | 1.00 | 1.00 | — |
| oscillator 1 % | 0.088 | 0.122 | 0.047 | 0.83 | 0.79 | 0.94 | SD score, SD F1 |
| oscillator 5 % | 0.108 | 0.204 | 0.147 | 0.83 | 0.67 | 0.77 | SD score, SF score, SD F1, SF F1 |
| van_der_pol 0 | 0.120 | 1.8e-5 | 2.6e-8 | 0.67 | 1.00 | 1.00 | — |
| van_der_pol 1 % | 0.123 | 0.0091 | 0.0091 | 0.67 | 1.00 | 1.00 | — |
| van_der_pol 5 % | 0.142 | 0.165 | 0.046 | 0.67 | 0.60 | 1.00 | SD score, SD F1 |

- **Clean data.** Both selections recover the exact support and forecast at integration
  accuracy. VPT is censored at the horizon in every clean cell, including SD and SF on clean Lorenz (10 of 10 seeds; re-review N-9). The defaults are worse wherever they
  cannot represent the truth or where the threshold equals the true coefficient: Van der Pol
  (x²y needs degree 3, F1 0.67), Duffing (x³, F1 0.78), and the oscillator (true −0.1 at the
  default threshold 0.1, F1 0.67).
- **Noisy data.**
  - Forecasting selection beats the defaults on both metrics in 6 of 8 noisy cells.
  - It is worse than the defaults in forecast score in 2 cells:
    - **oscillator 5 %:** 0.147 vs 0.108; F1 also lower, 0.77 vs 0.83;
    - **Lorenz 5 %:** 1.19 vs 0.63.
  - On Lorenz 1 % it is better (0.367 vs 0.422).
  - Discovery selection is worse than the defaults in forecast score in 5 of 8 noisy cells, and
    in F1 in 4 of 8.
  - In every noisy cell, better candidates were in the pool: the post hoc forecasting oracle
    reaches 0.41 on Lorenz 5 % and 0.04 on oscillator 5 %.
- **Lorenz 5 % hypothesis (not tested).** The validation rollout horizons (10/25/50 steps =
  0.02–0.1 time units at dt = 0.002) are much shorter than the test horizons (up to 2500 steps).
  Short-horizon rollout error may not identify the long-horizon forecaster of a chaotic system.
- **Refit instability.** The refit on train + validation changed the selected support in up to
  80 % of the cases (Lorenz 5 %; 0–40 % in the other noisy cells), and in none of the clean
  cases. The new `refit.support_changed` diagnostic makes this visible. It was added before
  freezing, after a smoke case. Selection compares the candidates' training-block fits, but the
  delivered model is a refit.
- **Coefficient error** (plan §C; results/reports/m6c_pilot.md):
  - Clean cells, selected models: ≤ 1e-7 relative, except SD on Van der Pol (4.4e-5).
  - Clean cells, defaults: 0.63 on Duffing and 0.45 on Van der Pol (missing terms), 0.05 on the
    oscillator and 2e-4 on Lorenz.
  - Noise: on the three 4-term systems it tracks F1 and is largest where SD drops terms at 5 %:
    Duffing 0.56 and Van der Pol 0.50 (SF: 0.34 and 0.008). On Lorenz 5 % the gap is in the
    coefficient values, not the support: SD and SF have the same F1 (0.873) and the same mean
    number of active terms (6.0), but errors 0.34 and 0.14 (corrected after re-review N-1).

## 3. Why the discovery rule underfits under noise (exploratory, post hoc)

- **The criteria rank candidates reasonably** (results/reports/m6c_criterion_validity.json;
  computed for the rollout, derivative and one-step criteria only, not for stability or AIC/BIC).
  - Against the test forecast score, the per-cell median Spearman ρ is 0.55–0.96.
  - Against −F1 it is 0.22–0.90, weakest at 5 % noise.
- **The rule is where the problem is.** Under 5 % noise, the preregistered tolerance rule with
  the derivative criterion keeps very sparse models. A 5 % tolerance on a loss dominated by the
  noise floor, followed by the fewest-terms tie-break, gives on average:
  - 2.0 of 4 active terms on the oscillator;
  - 1.8 of 4 on Van der Pol;
  - 2.2 of 4 on Duffing.
- **At 1 % the underfit appears only on the oscillator** (2.7 terms). Van der Pol (4.0, F1 1.0),
  Duffing (3.8, F1 0.97) and Lorenz (6.8 of 7, F1 0.985) do not underfit.
- **Plain argmin overfits instead.** At 5 % it gives F1 0.86 / 0.95 / 0.95 on the three systems
  above, and 20 terms for Lorenz against 7 true.
- **The rollout criterion with the same rule is less affected.** Model error compounds over the
  horizon and separates under-specified candidates from well-specified ones. Numbers:
  results/reports/m6c_rule_check.txt.
- **Consequence for the package default.** The default for `objective="discovery"` (derivative
  criterion; 5 % tolerance when there is one validation unit) underfit clearly at 5 % noise in
  this pilot. It is **not** changed, because this was found post hoc on the pilot data.
- **Proposed follow-up (needs a decision).** A preregistered comparison on fresh seeds of:
  - (a) the current rule;
  - (b) 1-SE over k validation blocks, which gives a noise-aware margin;
  - (c) a rule expressed in noise-floor units.

  It should include the rollout horizon for chaotic systems.

## 4. Forecasting modes (Q3, descriptive)

- **State path.**
  - Clean data with selection: exact to integration accuracy.
  - Under noise: see §2.
  - Lorenz VPT: SF 3.1 at 1 % noise and 1.5 at 5 %. LinearAR reaches 0.17 / 0.08 and
    persistence about 0.09.
- **History models, partial observation (x only):**
  - **Oscillator, clean:** the exact delay recursion is recovered (HT F1 1.0, score 1e-13).
  - **Oscillator, noisy:** history models lose to LinearAR and to the direct forecaster. At 1 %:
    DF 0.024, B1 0.18, HT 0.19, H0 0.53. With noisy windows, recursive history maps amplify the
    noise.
  - **Lorenz, x observed only:** no fitted arm forecasts well at the state-forecast origins.
    All of H0, HT, DF, B0 and B1 score ≥ 1.0. The context arms, which start from a later origin
    after the 60 % context, score 0.61–0.80.
  - **Tuned history on clean Lorenz x-only (HT) diverged in 67 % of its test forecasts.** It
    chose lags 8 with degree 2, which suggests that validation over short horizons picked an
    unstable long-lag model. This failure mode is confirmed and recorded for the M7 limitations.
- **Direct multi-step (experimental):**
  - It does well on linear and near-linear problems: on the oscillator with partial observation
    and noise it has the lowest score of all arms.
  - It does poorly on nonlinear full-state problems with lags 1 and frozen defaults: Lorenz
    scores 1.4–1.5, about persistence level.
  - **Not an equal-budget comparison:** DF used frozen defaults while HT was tuned (plan §A asks
    for equal information and budget; recorded as an M6 deviation, M6-R10).
  - It remains experimental.
- **Context forecasting (tune=True vs tune=False):**

  | cells | effect of tuning | score (tune=False → tune=True) |
  |---|---|---|
  | Duffing, Van der Pol, full oscillator, all noise levels | helps | e.g. Van der Pol 5 %: 0.30 → 0.086 |
  | full Lorenz, every noise level | hurts | 0 %: 7e-4 → 2.4e-3; 1 %: 0.024 → 0.14; 5 %: 0.12 → 0.39 |
  | clean partial oscillator | hurts | 2e-13 → 4e-3 |
  | other partial cells | within ±0.03 | — |

  - Tuned-context latency (fit + selection + rollout) per context: 2.5–8.6 s in the full view
    and 0.30–0.58 s in the partial view. Untuned: 0.007–0.16 s.
  - No fallback was triggered; every context had 600–3000 samples.
  - In this run, the tuned history context (partial view) kept L = 4 fixed and tuned degree and
    threshold only. That was the code at the freeze; since review M6-R3, `tune=True` also tunes L
    (protocol Addendum B).
- **Baselines:**
  - LinearAR (order ≤ 8) is the right control. On the linear oscillator it is exact on clean
    data and the best arm at 5 % noise.
  - Persistence is a weak floor everywhere (score 0.5–1.4).

## 5. Cost

- **State-family selection:** 1,090 fits per selection (121 candidates × (1 fit + 8 bootstrap
  refits) + 1 refit). Tuning wall time per case, single-threaded:

  | system | training samples | tuning time |
  |---|---|---|
  | oscillator | 1000 | 3.2–4.4 s |
  | Van der Pol | 2000 | 3.4–4.7 s |
  | Duffing | 2000 | 3.6–5.0 s |
  | Lorenz | 5000 | 9.2–15.9 s |

  The default arm, a fit plus its 6 forecasts, takes 0.03–0.39 s (re-review N-6).
- **History tuning:** 82 fits, 1.2–2.0 s.
- **The budget (200) does not bound the bootstrap refits.** `n_bootstrap=0` reduces a selection
  to 122 fits (docs/guide/selection.md).
- **Indicative only:** the run used 16 concurrent single-threaded cases on a shared 80-CPU host,
  so latencies are not benchmark-grade.

## 6. What this pilot does not show

- **Design limits:** 10 seeds and one sample size per system, with no sample-size factor.
- **Selection settings:** only one validation trajectory (no 1-SE rule), and the default pool
  and default rollout horizons.
- **Direct vs recursive:** no equal-budget comparison of direct and recursive forecasting.
- **Tiers:** development data only; the final and hidden tiers are sealed for M9.
- **Status of the explanations:** those in §2–§4 are exploratory hypotheses, except the
  rule-level counts, which are computed directly from the saved pools.
