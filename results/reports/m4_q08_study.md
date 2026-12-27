# Q-08 study (M4 S2): STLSQ threshold units under column normalization — report

* Preregistration: `research/m4/Q08_PROTOCOL.md` (commit `a2c05655`, before any result-producing run).
* Frozen protocol: `experiments/m4-q08-v1.yaml`. Adapter and hooks: commit `a6dfc6d2`
  (`sindy-bench/adapters/q08_study.py`, `sindy_bench.evaluate.{scale_states,scale_truth,score_q08}`,
  `systems.generate(cache=)`).
* Run: `results/runs/R20261227-125815-m4-q08-v1-q08_study-8e76`, clean tree at `a6dfc6d2`,
  **2016/2016 cases completed, 0 failed**, 13 min wall (16 single-threaded CPU jobs; 49 CPU-min
  in workers). Every case fits 78–186 STLSQ variants (3 arms × α ∈ {0, 0.05} × (default + K = P·D
  candidates)) on the same data.
* Analysis: `sindy-bench/tools/q08_analysis.py` → `results/reports/m4_q08_study.json` and the full
  tables `results/reports/m4_q08_study_tables.md` (all breakdowns with CIs).
* Rates are exact-support-recovery percentages, equal-weight over the 7 systems; 95 % CIs are
  stratified cluster-bootstrap intervals (clusters = (system, seed), 56 clusters). Primary
  contrasts use sign-flip p-values with Holm correction (family of 8).

Arms: **A1** `none` (no normalization, physical threshold) · **A2** `norm_normalized`
(normalize_columns=True, threshold_units="normalized", upstream, current default) · **A3**
`norm_physical` (normalize_columns=True, threshold_units="physical").

## 1. Answer

**The M3 0 % is not a bug and not mainly the threshold units. It is a combination of (b) the ridge
α = 0.05 acting in normalized units and (c) a default threshold value (0.1) that is far too small
for normalized units with noisy data. Threshold semantics (a) matter, but in the direction
opposite to the proposed default change: once the threshold is tuned on validation data,
normalized-unit thresholds are better than physical-unit thresholds.**

1. **Bug check (§7 of the preregistration): passed.** On the 28 datasets that coincide with M3
   (n_steps × 1, no scaling, noise ∈ {0, 0.01}, seeds 11/29, 7 systems) the A2/α=0.05/default fit
   reproduces the M3 candidate run `R20261227-033152-…-57de` coefficients to 4.7e-12 relative,
   with identical supports and metrics; M3 had already matched PySINDy 2.1.0 (36/36 equal n_active).
   The headline-variant refits through `sindy.SINDy` reproduced the direct optimizer coefficients
   exactly (24 192 refits, max |Δ| = 0).
2. **A2 at the M3 setting (default τ, α = 0.05) recovers 0.0 % [0.0, 0.0] of 2016 datasets** —
   in every system, noise level, sample size and scaling, with 13.3 false positives on average
   and 0.25 false negatives (the M3 pattern, now on 56× more data).
3. **Removing the ridge is the largest single fix**: A2 default α=0 recovers 23.6 % [22.6, 24.5]
   (C4 = +23.6 pp [22.6, 24.5], Holm p = 4e-4). With unit-norm columns the Gram matrix has unit
   diagonal and, for these polynomial libraries, eigenvalues down to 2.5e-4 (Lotka–Volterra),
   4e-4 (Lorenz), 8e-5 (Hopf); α = 0.05 exceeds 1–4 of the 6–10 eigenvalues in 5 of 7 systems,
   and the ridge biases the normalized coefficients by ≈ α·G⁻¹·c_n, where c_n = c·‖θ_j‖₂ is
   O(10²–10⁴), so false terms receive spurious mass far above τ = 0.1 even where no eigenvalue is
   below α (duffing, oscillator) (first iterate at the default τ: 89 % of false terms survive at
   α = 0.05 vs 62 % at α = 0). In physical units the same α is small against the Gram matrix
   (diagonal ≥ 17.8, smallest eigenvalue ≥ 1.8 except Hopf 1.8e-2): A1 α=0.05 vs α=0 changes
   recovery by −4.1 pp only.
4. **The default value 0.1 is wrong for normalized units under noise.** True normalized
   coefficients are 47×, 93× and 162× τ (median of the smallest true |c|·‖θ_j‖₂, n_steps × 0.25,
   1, 4: they grow as √N), while the spurious normalized coefficients produced by FD/noise error do
   not shrink as √N (their standard error is σ_residual·√((G⁻¹)_jj) with the N-free normalized
   Gram G), so a fixed normalized τ = 0.1 is below the noise floor: A2 α=0 default recovers 66.5 % on clean
   data but 24.8 %, 3.0 % and 0.0 % at 0.1 %, 1 % and 5 % noise. The validation-selected
   normalized thresholds are 5.6–10.2 (median, unscaled data), i.e. 50–100× the default.
5. **Threshold units at matched tuning budget (α = 0): normalized units win.** A2 selected
   46.3 % [44.3, 48.3] vs A3 (= A1) selected 36.2 % [34.7, 37.7]; C7 = −10.1 pp [−11.5, −8.6]
   (Holm p = 4e-4). A2 selected > A1 selected in every one of the 7 systems, at every noise level
   and sample size, and at scaling base 0.1 and 10 (tie at base 1: 48.4 vs 48.7) (tables). The pool also contains the exact support more often in
   normalized units (oracle 62.6 % vs 53.7 %).
6. **At the default α = 0.05, switching to physical thresholds helps little** (C2 = +4.3 pp
   [2.8, 5.9]; A3 default 4.3 %) and does not help at all after tuning (C6 = −0.0 pp
   [−1.3, 1.4], 6.4 % vs 6.4 %): the normalized-units ridge destroys the sparsity path in both
   normalized arms (oracle pool coverage 11.5 % and 11.7 %).

## 2. Headline: exact support recovery, % [95 % CI]

| setting | α | A1 none | A2 norm_normalized | A3 norm_physical |
|---|---|---|---|---|
| default τ | 0 | 31.8 [30.4, 33.2] | 23.6 [22.6, 24.5] | 31.8 [30.5, 33.1] |
| default τ | 0.05 | 27.7 [26.2, 29.1] | **0.0 [0.0, 0.0]** | 4.3 [2.8, 5.9] |
| validation-selected τ | 0 | 36.2 [34.7, 37.7] | **46.3 [44.3, 48.3]** | 36.2 [34.7, 37.7] |
| validation-selected τ | 0.05 | 30.4 [28.6, 32.0] | 6.4 [5.5, 7.4] | 6.4 [5.2, 7.6] |

Support F1 (same order of cells, default α=0 / α=0.05, selected α=0 / α=0.05):
A1 0.770 / 0.748 / 0.750 / 0.742; A2 0.627 / 0.452 / **0.776** / 0.598;
A3 0.770 / 0.562 / 0.750 / 0.607 (CIs in the tables file).

### Primary contrasts (preregistered, Holm over 8)

| id | contrast | A − B, pp [95 % CI] | Holm p | |
|---|---|---|---|---|
| C1 | default α=0.05: A2 − A1 | −27.7 [−29.1, −26.1] | 4e-4 | reject |
| C2 | default α=0.05: A3 − A2 | +4.3 [2.8, 5.9] | 1e-3 | reject |
| C3 | default α=0: A3 − A2 | +8.2 [6.8, 9.7] | 1.6e-3 | reject |
| C4 | default A2: α=0 − α=0.05 | +23.6 [22.6, 24.5] | 4e-4 | reject |
| C5 | default A3: α=0 − α=0.05 | +27.5 [25.7, 29.3] | 4e-4 | reject |
| C6 | selected α=0.05: A3 − A2 | −0.0 [−1.3, 1.4] | 1 | — |
| C7 | selected α=0: A3 − A2 | −10.1 [−11.5, −8.6] | 4e-4 | reject |
| C8 | selected α=0.05: A1 − A2 | +24.0 [22.5, 25.4] | 4e-4 | reject |

(The smallest attainable sign-flip p is 5e-5 with 20 000 draws.)

## 3. Breakdowns (exact recovery %, selected cells; full tables with CIs in `m4_q08_study_tables.md`)

**By system** (A1 α0 default · A2 α0 default · A2 α0.05 default · A1 α0 selected · A2 α0 selected):

| system | A1/def/α0 | A2/def/α0 | A2/def/α0.05 | A1=A3/sel/α0 | A2/sel/α0 |
|---|---|---|---|---|---|
| oscillator | 58.0 | 37.5 | 0.0 | 44.8 | 45.8 |
| lorenz | 20.8 | 0.0 | 0.0 | 30.6 | 43.1 |
| van_der_pol | 33.0 | 30.9 | 0.0 | 46.9 | 59.7 |
| duffing | 25.7 | 45.1 | 0.0 | 32.6 | 42.0 |
| lotka_volterra | 45.1 | 24.7 | 0.0 | 49.3 | 62.8 |
| hopf | 13.5 | 22.6 | 0.0 | 28.8 | 34.4 |
| rossler | 26.4 | 4.2 | 0.0 | 20.5 | 36.1 |

**By noise**: default τ, α = 0: A1/A3 47.8, 40.7, 28.0, 10.7 vs A2 66.5, 24.8, 3.0, 0.0 (noise 0,
0.1 %, 1 %, 5 %). Selected, α = 0: A1/A3 48.6, 63.5, 29.0, 3.8 vs A2 65.9, 80.6, 33.3, 5.4.
At 5 % noise every configuration is ≤ 11.5 % (A1 default best); FD2 on noisy data is the
binding limitation there, not the threshold units.

**By sample size** (n_steps × 0.25, 1, 4; fixed dt): A1 default α0 22.3, 34.5, 38.5;
A2 default α0 17.7, 26.0, 26.9; A2 selected α0 37.5, 51.0, 50.3; A1 selected α0 32.1, 37.6, 38.8.
A2 default α0.05 is 0.0 at every size.

**By feature scaling** (base 0.1, 1, 10; state j × base^j, truth transformed):
A1/A3 default α0 15.0, **68.8**, 11.6 — physical thresholds are not scale invariant (the M3
per-system defaults were chosen for base 1); A2 default α0 28.7, 26.0, 15.9;
A1/A3 selected α0 25.7, 48.7, 34.2; A2 selected α0 41.4, 48.4, 49.1 — tuned normalized thresholds
are nearly invariant to input scaling (they remain sensitive to output scaling because the
single threshold is shared across outputs and the targets are not normalized).

**Secondary metrics** (pooled medians): test-derivative NRMSE A1 default α0 0.229 (dominated by
scaled cases where the physical default deletes true terms), A2 default α0 0.0054, A2 selected α0
0.0017, A1 selected α0 0.0015; coefficient relative error A2 selected α0 0.0033 vs A1 selected
α0 0.0066; rollout NRMSE at 10 % of the window 0.0025 vs 0.0022; rollout failure (non-finite or
step limit) 4.2 % for both selected α0 configurations, 8–12 % for the default configurations.

## 4. Is A3 equivalent to A1 up to conditioning?

**Yes at α = 0, no at α > 0, and this explains the difference.**
* At α = 0 STLSQ with normalized columns and physical-unit thresholds solves the same least-squares
  problems and compares the same physical coefficients with τ; normalization only changes the
  conditioning of the solves. Measured: 43 488 / 43 488 variants (default and every candidate,
  all datasets) have identical supports (H2 holds: 100 % ≥ 99 %); coefficient max relative
  difference median 3.5e-16, 99th percentile 2.6e-11, max 4.7e-9 (the scaled libraries have
  column norms spanning up to ~10⁷ within one library). All A1/A3 α = 0 rates in every
  table are therefore identical.
* At α = 0.05 only 14.9 % of variants have identical supports: the ridge penalty is α‖c_n‖² on
  normalized coefficients in A3 (= a column-weighted ridge Σ α‖θ_j‖² c_j² in physical units) but
  α‖c‖² in A1. A3 α=0.05 inherits the harmful normalized-units ridge (default 4.3 %, selected
  6.4 %), whereas A1 α=0.05 stays close to A1 α=0 (27.7 % / 30.4 %). `threshold_units="physical"`
  thus does not make normalization a pure conditioning device unless α is also expressed in
  physical units (or α = 0).

## 5. Recommendation (the user decides)

Preregistered rule (§8): change the default to `"physical"` only if C2 > 0 significantly **and**
the lower CI bounds of C6 and C7 are > −5 pp. C2 holds (+4.3 pp), C6 holds (−1.3), **C7 fails
(−11.5)**. **Recommendation: keep `threshold_units="normalized"` as the default** (no package
change), and document what the units mean.

Evidence-based additions for the user's consideration (each would be a class-3 change needing its
own decision record; not implemented here):
1. The harmful component of the M3 configuration is **α = 0.05 in normalized units**. With
   `normalize_columns=True` either default α to 0 or express α in physical/Gram-relative units;
   this is the change with the largest measured effect (C4 +23.6 pp at default τ; oracle pool
   coverage 11.5 % → 62.6 %).
2. The normalized threshold scale grows with √N (‖θ_j‖₂ is an L2 norm, not an RMS), so no single
   normalized τ is appropriate across sample sizes and noise; document that normalized thresholds
   must be tuned (validation-selected values here: median 5.6–10.2, 10–90 % range 0.04–358), and
   consider RMS (√N-free) normalization as a separately studied option.
3. If the user nevertheless prefers `"physical"` for interpretability, the risks are measured
   here: −10.1 pp exact recovery under tuning at α = 0, loss of input-scale robustness (selected
   A1/A3 drops to 25.7 % / 34.2 % at scaling base 0.1 / 10 vs 41.4 % / 49.1 % for A2), no benefit
   at α = 0.05 after tuning, and a semantic break for users porting PySINDy configurations into the
   native API. `sindy.compat.pysindy` must keep upstream (normalized) semantics in any case.

## 6. Limitations

* One differentiation method (FD2) and one library per system; at 5 % noise all arms are poor.
* The validation selector uses FD derivatives of the observed validation trajectory; on clean
  long trajectories it prefers slightly denser models (FD truncation error is fitted by extra
  terms: noise 0, n_steps × 4, A1 selected 31.5 % vs default 47.6 %), and the hand-chosen M3
  defaults (tuned for unscaled data at M3) beat it at scaling base 1. These affect all arms
  identically and do not change the arm ordering under selection.
* A single threshold is shared across outputs; with feature scaling the output scales differ by
  up to 10⁴, which limits every arm (target normalization was not studied).
* α was crossed (0, 0.05) but not tuned; the threshold-only budget K = P·D is the same for all arms.
* 8 seeds per system; CIs are cluster-bootstrap over seeds (datasets within a cluster share ICs).

## 7. Preregistration deviations

None in design, data or analysis. Two clarifications: (i) the analysis script also reports
diagnostics not listed explicitly in §5 (selected thresholds by sample size, Gram spectra of the
training libraries); they are descriptive and were added after seeing the results. (ii) The
"first-iterate" diagnostic counts terms at the default threshold on the unthresholded ridge
coefficients; it is computed exactly as preregistered.

## 8. Attempts log

| # | what | outcome |
|---|---|---|
| 1 | draft run `R20261227-124902-m4-q08-draft-v0-q08_study-753b` (24 cases, lorenz + duffing, seed 11) with a fixed 5 % relative validation tolerance | worked mechanically; inspection showed the selector dropping true damping terms at 1 % noise and keeping dense models on clean data → selector changed (before freezing) |
| 2 | draft run `R20261227-125047-m4-q08-draft-v0-q08_study-6dc9` (same subset) with the 1-SE block rule | adopted; cost estimate 2–22 s/case → 2016 cases in ≈ 20–30 min |
| 3 | additivity check (`sindy-bench/tools/q08_identity_check.py`, output `results/reports/m4_q08_identity_check.txt`): 139 sampled cases of every existing protocol, HEAD vs modified evaluator | 0 differences (data hashes, fit/query arrays, evaluator arrays, truth) |
| 4 | test suite `pytest tests` (sindy-dev) with the hooks, plus new `tests/bench/test_q08_hooks.py` (scaled truth reproduces scaled derivatives; cache identical; hooks opt-in) | all passed (the suite regenerates `results/reports/m4_negative_controls.*` as a side effect; those files were restored, not committed) |
| 5 | frozen run `R20261227-125815-m4-q08-v1-q08_study-8e76` on clean committed tree `a6dfc6d2` | 2016/2016 completed, no failures, no resume needed |

Bulky per-case arrays (`work/*/artifacts/*.npz`, 1.7 GB) are kept on disk in the study worktree
and not committed (`.gitignore`); their sha256 are in `results/reports/m4_q08_artifact_sha256.txt`.
