# M6c pilot: findings (discovery- vs forecasting-selected models)

- **Run:** R20261227-230132-m6c-pilot-v1-m6c_pilot-6a55; 180/180 cases completed, no failed cases.
- **Preregistration:** research/m6/M6C_PROTOCOL.md, frozen at 075e2261.
- **Results:** preregistered analysis in results/reports/m6c_pilot.md and .json.
- **Exploratory, post hoc analyses** (marked as such): results/reports/m6c_criterion_validity.json
  and results/reports/m6c_rule_check.txt.
- **Data:** development data only (seeds 6001–6010, the generator's test split). The M9 final and
  hidden tiers were not touched.

## 1. Primary contrasts (preregistered)

Pooled over the 12 full-observation cells (4 systems × 3 noise levels). Cell-stratified bootstrap
over 10 seeds, two-sided sign-flip test, Holm over 4 contrasts.

| id | contrast | estimate | 95 % CI | p (Holm) | reading |
|---|---|---|---|---|---|
| P1 | forecast score SD − SF | +0.043 | [0.025, 0.065] | 0.0002 | the forecasting pick forecasts better |
| P2 | support F1 SD − SF | −0.069 | [−0.086, −0.054] | 0.0002 | the forecasting pick **also** recovers support better |
| P3a | support F1 SD − D0 | +0.093 | [0.071, 0.113] | 0.0002 | discovery selection beats the defaults on support |
| P3b | forecast score D0 − SF | +0.050 | [−0.026, 0.112] | 0.27 | no significant forecasting gain over the defaults overall |

**Answer to Q1 in this pilot.** The model chosen with `objective="discovery"` is often *not* the
best forecaster. It is also not the best at discovery: the forecasting pick has the higher support
F1 (P2 < 0, the opposite of the preregistered alternative). There is no trade-off in which each
objective wins on its own metric. Under noise, the derivative-error criterion combined with the
preregistered tolerance rule is dominated by the rollout criterion on both metrics. On clean data
the two objectives choose the same model (same-model rate 100 % in every 0-noise cell).

Per-cell verdicts (preregistered rule):
- **supported** in 5 cells: all clean cells except Van der Pol, plus Duffing at 1 % and Van der Pol
  at 1 %;
- **rejected** in 4 cells: Duffing 5 %, oscillator 1 %, Van der Pol 5 %, and Van der Pol at 0 %;
- **inconclusive** in 3 cells: Lorenz 1 % and 5 %, oscillator 5 %.

The Van der Pol 0 % rejection is an artefact of the relative rule. Both scores are about 1e-8 and
the difference is 1.8e-5 NRMSE. The relative difference is large (median 524) and the equivalence
margin (5 % of 2.6e-8) is far below integration error. The rule is applied as frozen, and this
cell should be read as practically equivalent.

## 2. Selected vs default (Q2)

- **Clean data.** Both selections recover the exact support and forecast to integration accuracy
  in every system (score ≈ 1e-8; VPT censored at 5 time units). The defaults are worse wherever
  they cannot represent the truth or the threshold is at the true coefficient:
  - Van der Pol (x²y needs degree 3): F1 0.67;
  - Duffing (x³): F1 0.78;
  - oscillator (true −0.1 at the default threshold 0.1): F1 0.67.
- **Noisy data.** Forecasting selection beats the defaults on oscillator 1 %, Van der Pol 1 %/5 %
  and Duffing 1 %/5 %. It is **worse than the defaults on noisy Lorenz** (score 1.19 vs 0.63 at
  5 %; 0.37 vs 0.42 at 1 %, which is better). Better candidates were in the pool: the post hoc
  forecasting oracle reaches 0.41.
  - **Hypothesis, not tested:** the validation rollout horizons (10/25/50 steps = 0.02–0.1 time
    units at dt = 0.002) are far shorter than the test horizons (up to 2500 steps). Short-horizon
    rollout error does not identify the long-horizon forecaster of a chaotic system.
  - The selected support also changed at refit in 80 % of the Lorenz 5 % cases (next bullet).
- **Refit instability.** The refit on train + validation changed the selected support in up to
  80 % of cases (Lorenz 5 %); it never did on clean data. The new `refit.support_changed`
  diagnostic (added before freezing, after a smoke case) makes this visible to users. Selection
  ranks candidates by their training-block fits, and the delivered model is a refit.

## 3. Why the discovery rule underfits under noise (exploratory, post hoc)

- **Rank validity.** Every validation criterion ranks the pool candidates in reasonable agreement
  with the test outcomes (median Spearman ρ 0.55–0.96 per cell;
  results/reports/m6c_criterion_validity.json). The criteria themselves are informative.
- **The rule.** Under 5 % noise the tolerance rule keeps very sparse models with the derivative
  criterion. Tolerance 5 % on a loss dominated by the noise floor, followed by the fewest-terms
  tie-break, gives:
  - oscillator: 2.0 active terms, truth 4;
  - Van der Pol: 1.8 terms, truth 4;
  - Duffing: 2.2 terms, truth 4.

  Plain argmin overfits instead (Lorenz 5 %: 20 terms, truth 7), with F1 0.86 / 0.95 / 0.95 on
  the first three systems. The rollout criterion is less affected because model errors compound
  over the horizon, which widens the gap between under- and well-specified candidates.
  Numbers: results/reports/m6c_rule_check.txt.
- **Consequence:**
  - In this pilot the package default for `objective="discovery"` (derivative criterion, 5 %
    tolerance when there is one validation unit) is miscalibrated under noise ≥ 1 %.
  - This is *not* changed here, because it was found post hoc on the pilot data.
  - Proposed follow-up (needs a decision): a preregistered comparison on fresh seeds of
    (a) the current rule, (b) 1-SE over k validation blocks, which gives a noise-aware margin, and
    (c) a rule in noise-floor units. The same comparison would cover the rollout horizon for
    chaotic systems.

## 4. Forecasting modes (Q3, descriptive)

- **State path.** With selection on clean data it is exact to integration accuracy. Under noise it
  is competitive except on Lorenz (above). Lorenz VPT: 3.1 at 1 % noise, 1.5 at 5 %, against 0.2 /
  0.1 for LinearAR and about 0.09 for persistence.
- **History, partial observation (x only).**
  - Oscillator: the exact delay recursion is recovered on clean data (HT F1 1.0, score 1e-13).
    Under noise, history models lose to LinearAR and DirectForecaster: at 1 %, DF 0.024, B1 0.18,
    HT 0.19, H0 0.53. With noisy windows, recursive history maps amplify the noise.
  - Lorenz in x only: nothing forecasts well (all scores ≥ 1.0). Tuned history (HT) **diverged in
    67 % of the clean-data forecasts** (lags 8, degree 2). Validation on short horizons selected
    an unstable long-lag model. This is a confirmed failure mode, recorded for the M7
    limitations.
- **Direct multi-step (experimental).** Strong on linear and near-linear problems (oscillator
  partial with noise: best of all arms). Poor on nonlinear full-state problems with lags 1 and
  frozen defaults (Lorenz score 1.4–1.5, about persistence level). It stays experimental.
- **Context forecasting.**
  - Clean and low-noise contexts: tuning helps on oscillator, Van der Pol and Duffing.
  - Lorenz: `tune=False` beats `tune=True` (1 %: 0.024 vs 0.14; 5 %: 0.12 vs 0.39).
  - Tuned-context latency is 3–8 s per context (fit + selection + rollout), against 0.01–0.06 s
    untuned. No fallback was triggered: every context had 600–3000 samples.
- **Baselines.**
  - LinearAR(L ≤ 8) is the right control: on the linear oscillator it is exact on clean data and
    best at 5 % noise.
  - Persistence is a weak floor everywhere (score 0.5–1.4).

## 5. Cost

- **State-family selection:** 1,090 fits per selection (121 candidates × (1 fit + 8 bootstrap
  refits) + 1 refit). Tuning time 3.3–4.7 s for T = 2000 and 11–14 s for Lorenz (T = 5000),
  single-threaded. The default fit takes 0.03–0.3 s.
- **History tuning:** 82 fits, 1.3–1.8 s.
- **Shared host:** the run used 16 concurrent single-threaded cases on a shared 80-CPU host.
  Latencies are therefore indicative, not benchmark-grade.

## 6. What this pilot does not show

- **Scale of the study.** It covers 10 seeds and one sample size per system, with no sample-size
  factor.
- **Selection settings.** Only one validation trajectory was used (no 1-SE rule), and the default
  pool and default rollout horizons.
- **Tiers.** Development data only; the final-test and hidden tiers are sealed for M9.
- **Status of the explanations.** The explanations in §2–§3 are exploratory hypotheses, except the
  rule-level numbers, which are computed directly from the saved pools.
