# M8f Phase C report: weak-form PDE ridge scaling

Study `m8f-c`. Protocol `research/m8f/M8F_C_PROTOCOL.md`, frozen in commit 1568a24ffc
(sha256 20c7b7775d38d04d89e0aeaf0cc204f4a9d3392a96936729ead7e48887fb1878) before the measured
run. Run `research/m8f/runs/R20261230-124614-m8f-c` (manifest, `cases.jsonl.gz` with every case
and arm, run log). Analysis output: `research/m8f/results/m8f_c_analysis.{md,json}`, produced by
the frozen `research/m8f/m8f_c_analysis.py`. Development seeds 6401–6430 only. No change to
`src/sindy`, to defaults, to frozen files or to the harness registries.

## 1. Summary

* **No scale-aware α rule beats the default enough to adopt.** Under the preregistered rule the
  outcome is **"conditionally D"** (validation-selected α): D beats the default on exact recovery
  by +6.7 pp [+4.6, +8.8] (Holm p = 0.00025). It fails R2: it is 4.3 pp [−6.2, −2.5] worse than the
  guide's α = 1e-5. It also fails R4: its support is identical across scales less often than the
  default's (22.3 % vs 25.0 %). D is a reasonable opt-in. It should not be the default.
* **The two "relative" rules make things worse.** Normalized columns with α = 0.05 and physical
  threshold units (C1) lose 41.5 pp [−43.0, −40.3]. α = 1e‑3 × the median squared column norm
  (B2) loses 20.2 pp [−21.9, −18.5]. Both effects are Holm-significant, and every system is
  worse.
* **The best arm was a reference arm, α = 0** (F, not a candidate). It scored 78.9 % exact
  against 58.6 % for the default (+20.3 pp [+19.3, +21.2]) and 69.6 % for α = 1e‑5 (+9.3 pp).
  It also had the lowest coefficient error and the best scale invariance (32.3 %). It loses
  17.3 pp on heat, though, which fails the R3 guard. By the protocol it is therefore flagged for a
  confirmatory study, not recommended.
* **Mechanism.** With `unbias=True` the ridge only affects which terms are selected, because the
  final coefficients are refitted without it. Weak-form column norms span several orders of
  magnitude across terms. A single α therefore crushes the small columns: the high-degree
  products here, and on the Burgers tutorial the u_xx term. Scaling α to a median does not fix
  this, and normalizing the columns at α = 0.05 over-shrinks correlated columns, as Q-08 found
  for ODEs. The ridge also acts as an accidental prior against small-norm (high-degree) columns.
  That prior helps heat when the amplitude or units are small, which is why α = 0.05 is 100 % on
  heat.
* **Scale invariance does not exist in this pipeline for any arm.** The hard threshold acts on
  physical coefficients, and different terms carry different units: under u → s u or (x, t) →
  a (x, t), a spurious term's coefficient rescales differently from the true terms'. Even C1,
  whose ridge is exactly invariant to column scaling, is never support-invariant (0 %). The
  ridge choice cannot by itself make PDE recovery unit-free.

## 2. Existing evidence (before this study)

| source | finding |
|---|---|
| M5b (research/m5/M5B_PROTOCOL.md; results/reports/m5b_pde_after_review.md) | α = 1e‑5, threshold 0.05: weak form exact on burgers_pde and lambda_omega at 0/1/5 % noise (5 seeds); strong FD2 loses Burgers under noise. α was fixed after scratch fits on Burgers (truth known). |
| M8c U2, M8d (docs/pde.md; results/reports/m8d_report.md) | Default α = 0.05: empty weak heat model and wrong plausible Burgers model in the tutorial. The warning (α > 1 % of ‖θ_j‖² for a column with ≥ 1 % target share) was calibrated to fire on both and stay silent at 1e‑5. |
| Q-08 / Q-08b (D-0017, D-0021; ODE) | With `normalize_columns=True`, the ridge α = 0.05 in normalized units was the largest cause of lost recovery (+23.6 pp at α = 0); tuned ridge did not beat α = 0. |

## 3. Design (as preregistered)

4 systems (Burgers and λ–ω from the registry; heat (exact Fourier solution) and
Kuramoto–Sivashinsky (ETDRK4, refinement-checked) generated in the study script) × 30 seeds ×
noise {0, 0.1, 1, 5 %} × 5 feature-scale cells. The cells are base; u × 0.1; u × 10; (x, t) × 0.1;
(x, t) × 10. The truth is transformed exactly and every scale cell uses the same noise
realization. That makes 2400 cases, 9 weak-form arms and 4 strong-form reference arms. The
threshold in every arm is ½ min |true coefficient|, an oracle design constant that isolates the
ridge. Arms: A α = 0.05; B1 α = 0.05·m; **B2 α = 1e‑3·m** (m = median ‖θ_j‖²); **C1**
normalize_columns, α = 0.05, physical threshold units; C1b the same with α = 1e‑3; C2 normalized
threshold units; **D** α chosen on a held-out time block by weak residual, grid g·m with
g ∈ {0, 1e‑8 … 1}; E α = 1e‑5 (reference); F α = 0 (reference). Bold marks the candidates.
Identity check: optimizer-on-weak-rows equals `sindy.fit` in all 480 checks (maximum difference
0.0).

## 4. Results

### 4.1 Overall (weak form; equal weight over systems; 95 % cluster-bootstrap CI)

| arm | exact % | CI | F1 | mean coef. rel. err | failures |
|---|---|---|---|---|---|
| A_default (α = 0.05) | 58.6 | [58.0, 59.2] | 0.767 | 0.202 | 0 |
| B1 α = 0.05·m | 19.5 | [18.1, 20.8] | 0.472 | 0.451 | 0 |
| **B2 α = 1e‑3·m** | 38.5 | [36.8, 40.0] | 0.693 | 0.235 | 0 |
| **C1 normalized, α 0.05, physical** | 17.1 | [15.6, 18.3] | 0.533 | 0.339 | 0 |
| C1b normalized, α 1e‑3, physical | 49.2 | [46.5, 51.8] | 0.808 | 0.036 | 0 |
| C2 normalized, α 0.05, normalized units | 9.3 | [6.9, 11.7] | 0.499 | 0.183 | 0 |
| **D validation-selected α** | 65.3 | [63.3, 67.4] | 0.883 | 0.024 | 0 |
| E α = 1e‑5 (reference) | 69.6 | [68.5, 70.6] | 0.868 | 0.020 | 0 |
| F α = 0 (reference) | **78.9** | [77.9, 79.8] | **0.922** | **0.0068** | 0 |
| strong A / C1 / E / F | 23.6 / 5.5 / 28.7 / 28.7 | | 0.46 / 0.31 / 0.50 / 0.49 | 0.56 / 0.71 / 0.53 / 0.53 | 0 |

At base scale only (natural units) the exact-recovery means are: A 74.0, B2 50.2, C1 24.0,
D 77.3, E 96.3, F 96.5. Burgers at base scale with the default fails in 120 of 120 cases (all
noise levels), which replicates U2.

### 4.2 Primary contrasts (exact recovery, pp; Holm over P1–P5)

| id | contrast | estimate | 95 % CI | p (Holm) | burgers / heat / ks / λ–ω |
|---|---|---|---|---|---|
| P1 | C1 − A | −41.5 | [−43.0, −40.3] | 0.00025 | −40.0 / −42.5 / −29.5 / −54.2 |
| P2 | B2 − A | −20.2 | [−21.9, −18.5] | 0.00025 | −19.8 / −21.3 / −36.2 / −3.3 |
| P3 | D − A | **+6.7** | [+4.6, +8.8] | 0.00025 | +16.0 / −9.0 / +9.8 / +10.0 |
| P4 | C1 − E | −52.5 | [−54.0, −51.3] | 0.00025 | |
| P5 | D − E | −4.3 | [−6.2, −2.5] | 0.0051 | −1.0 / −2.2 / −23.3 / +9.3 |

The sign-flip p-values are at the resolution floor (1/20 001) except P5. Secondary contrasts
(uncorrected): F − A +20.3 [+19.3, +21.2] (burgers +32.7, heat −17.3, ks +34.8, λ–ω +30.8);
E − F −9.3 [−10.0, −8.5]; D − F −13.5 [−15.5, −11.5]; C1b − A −9.4 [−12.0, −6.9]; B1 − A
−39.1; C2 − A −49.3. F1 and coefficient error point the same way. D − A on F1 is +0.116
[+0.106, +0.125], and on mean coefficient error it is −0.178 [−0.187, −0.168]. F has the lowest
error. Among exact recoveries, coefficient errors are the same across arms (refit without
ridge): about 1e‑7 for Burgers clean, 3e‑3 at 5 % noise, and 4e‑2 for λ–ω at 5 % noise.

### 4.3 By system × noise (weak, exact %)

| system | noise | A | B2 | C1 | D | E | F |
|---|---|---|---|---|---|---|---|
| burgers | 0 / 0.1 / 1 / 5 % | 40 / 40 / 40 / 40 | 20 / 20 / 20 / 21 | 0 / 0 / 0 / 0 | 79 / 57 / 44 / 44 | 60 / 60 / 59 / 49 | 100 / 81 / 61 / 49 |
| heat | ″ | 100 / 100 / 100 / 100 | 90 / 90 / 84 / 51 | 58 / 58 / 58 / 56 | 100 / 99 / 86 / 79 | 100 / 100 / 97 / 75 | 100 / 97 / 74 / 60 |
| ks | ″ | 41 / 41 / 40 / 40 | 4 / 4 / 4 / 5 | 11 / 11 / 11 / 11 | 51 / 49 / 50 / 50 | 75 / 75 / 75 / 69 | 77 / 77 / 77 / 70 |
| λ–ω | ″ | 59 / 59 / 59 / 39 | 55 / 55 / 55 / 39 | 0 / 0 / 0 / 0 | 63 / 80 / 68 / 45 | 60 / 60 / 60 / 39 | 100 / 100 / 82 / 58 |

### 4.4 Feature scales (weak, exact %; base / u×0.1 / u×10 / (x,t)×0.1 / (x,t)×10)

| system | A | D | E | F |
|---|---|---|---|---|
| burgers | 0 / 0 / 100 / 0 / 100 | 28 / 21 / 100 / 31 / 100 | 85 / 0 / 100 / 0 / 100 | 86 / 27 / 100 / 51 / 100 |
| heat | 100 / 100 / 100 / 100 / 100 | 100 / 68 / 100 / 87 / 100 | 100 / 94 / 100 / 72 / 100 | 100 / 49 / 100 / 64 / 100 |
| ks | 99 / 0 / 100 / 2 / 1 | 88 / 55 / 75 / 0 / 33 | 100 / 94 / 100 / 2 / 72 | 100 / 96 / 100 / 2 / 78 |
| λ–ω | 97 / 0 / 83 / 0 / 92 | 93 / 71 / 64 / 24 / 68 | 100 / 0 / 83 / 0 / 92 | 100 / 98 / 83 / 53 / 92 |

**Scale invariance** (support identical in all 5 cells, mean over noise): A 25.0 % (this is heat
only), B2 10.2, C1 0.0, C1b 3.1, C2 0.0, D 22.3, E 18.3, F 32.3. Contrasts with A: C1
−25.0 pp, B2 −14.8 [−17.7, −11.9], D −2.7 [−5.2, −0.2], F +7.3 [+5.6, +9.0]. Every fixed absolute
α (A, E) breaks somewhere under rescaling, and α = 1e‑5 too: Burgers and λ–ω fall to 0 % at
u × 0.1 or (x, t) × 0.1. α = 0 degrades least but is not invariant, because the threshold is not
(§1).

### 4.5 Strong form (reference)

Strong FD2 fails whenever there is noise, for every arm: 0 % exact at ≥ 0.1 % noise for Burgers
and KS, and at ≥ 1 % for heat. The ridge matters little there: E ≈ F ≥ A, and C1 is worst. Across
all arms the weak form is much more robust, as in M5b.

### 4.6 The current U2 warning (arm A, weak form)

| | wrong model | exact |
|---|---|---|
| warning | 902 | 265 |
| no warning | 91 | 1142 |

When the warning fires, the model is wrong 77 % of the time. When it is silent, the model is
wrong 7 % of the time. Of the warned wrong cases, α = 0 recovers 586 (65 %). For arm E the
warning is rarer but more specific: 443 of 491 warned fits are wrong. For the strong form it is
less useful (718 wrong of 812 warned, but 1115 wrong fits unwarned, because noise is the main
failure there). The warning is informative and should stay. Its advice to use alpha=1e-5 is
not scale-free (§4.4).

## 5. Decision (preregistered rule, §7)

| candidate | R1 (> A, Holm) | R2 (vs E ≥ −5 pp) | R3 (no system < −10 pp) | R4 (invariance ≥ A) | verdict |
|---|---|---|---|---|---|
| C1 normalize_columns, α 0.05 | no | no | no | no | not |
| B2 α = 1e‑3 · median ‖θ‖² | no | no | no | no | not |
| D validation-selected α | **yes** (+6.7) | no (CI low −6.2) | yes (heat −9.0) | no (22.3 vs 25.0) | **conditional** |

**Recommendation: conditionally D.** Do not change the PDE default α. Offer validation-selected
α only as an opt-in or documented recipe, for example as part of the planned `alpha="auto"` for
PDE fits (proposal item 7), and not as the default. Making α relative to the column norms, by
either the median rule or `normalize_columns=True` at α = 0.05, is **not** supported; it is
clearly harmful.

Flag for a confirmatory, preregistered comparison: **α = 0 (or a very small α) for weak-form
PDE fits.** It is the best arm overall and on 3 of 4 systems, and it fails the R3 guard on heat
(−17.3 pp). The heat loss comes from small-amplitude or small-unit cells with noise, where the
ridge happened to suppress tiny high-degree columns. A confirmatory study should test α = 0
together with a scale-aware threshold rule (for example a threshold relative to the target
scale, or threshold selection on a held-out block), because the threshold, not the ridge, is
what breaks scale invariance.

## 6. What the PDE ridge warning should say

Keep the trigger, which is informative (PPV 77 %, NPV 93 % on arm A). Change the advice to:

> PDE fit: the ridge penalty alpha=… is large next to the scale of N library column(s) (…;
> alpha/‖column‖² up to …): their coefficients are shrunk and true terms can be dropped or
> replaced. Lower alpha (alpha=0 often works best for weak-form fits; with unbias=True the ridge
> only affects which terms are selected) and check that the selected terms do not change when
> alpha is lowered further. normalize_columns=True does not fix this. (docs/pde.md)

docs/pde.md should state the same points:
* A fixed α, including 1e‑5, is not unit-free. Rescaling u or (x, t) by 10 can turn a correct
  fit into a wrong one.
* α = 0 or α chosen on a held-out time block gave better recovery in these tests than α = 0.05.
* `normalize_columns=True` with the default α = 0.05 was much worse.
* The threshold is in physical units, so it must also be chosen for the data's units.

These are text changes only. They are left to the user's decision and were not made here.

## 7. Costs

Measured run: 9 min 6 s wall on 16 processes; 131 CPU-min of user time and 8660 CPU-s summed
over jobs (about 2.4 CPU-hours). Generation took 1122 s. Weak rows took 1556 s, of which λ–ω
was 980 s. Strong-form fits took 5749 s, the dominant cost. All weak-arm optimizer fits together
took under 90 s: a median of 1.5–2.2 ms per fit, and 15.8 ms for D. D costs about 8× a single
STLSQ fit, plus two extra weak-row builds (fit and validation blocks), about 1.6× the row cost.
Smoke run and pilot: about 15 CPU-min. Total for Phase C: about 2.7 CPU-hours. CPU only, no GPU,
no paid compute.

## 8. Limitations

* **Oracle threshold.** τ = ½ min |true coefficient| uses the truth, identically in every arm.
  Absolute recovery rates are optimistic, and in real use the threshold problem is at least as
  important as the ridge problem.
* The scale-invariance metric covers the whole pipeline. With a physical-unit threshold no ridge
  rule can be support-invariant, so R4 compares arms in a regime where none is invariant.
* Four systems, one library and one window per system, periodic 1-D/2-D grids, additive
  Gaussian noise, one trajectory per fit. The candidate constants (1e‑3 for B2; the D grid, tie
  rule and 60/40 block split) were fixed a priori and not tuned. Other constants could do
  better; for C1b (α = 1e‑3 normalized), the secondary result was still −9.4 pp vs A.
* Heat and KS were generated by study code, not by the frozen registry (KS refinement: h/2
  changes the field by 2.9e‑5, 2n by 4.2e‑7).
* Standalone script instead of `./h` (`harness/adapters.yaml` is frozen); this deviation was
  preregistered. No amendments.
* Development data only. These results do not cover the sealed sets.

## 9. Records

* `research/m8f/runs/R20261230-124614-m8f-c/manifest.json`: commit 1568a24ffc, clean tree,
  protocol / script sha256, host, versions, wall time; `cases_sha256`
  = the sha256 of `cases.jsonl.gz` (31 200 rows, 3.1 MB, committed).
* `research/m8f/runs/smoke-1/` (throwaway seeds 9904–9906).
* No failed or interrupted measured runs; 0 generator failures; 0 fit failures.
