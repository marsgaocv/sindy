# M8f Phase D report: weak-form ridge α, fixed vs automatic, with a truth-free threshold

Study `m8f-d` (D-0046). Protocol `research/m8f/M8F_D_PROTOCOL.md`, frozen in commit dd28185097
(`research/m8f/M8F_D_FREEZE.json`: protocol, runner, analysis, and the imported Phase C script)
before any smoke or measured run. Smoke: `results/m8f/phaseD/SMOKE_NOTE.md` (seeds 9907–9909,
pipeline only). Measured run `results/m8f/phaseD/R20261230-213358-m8f-d` (clean tree at
465b3fc01f; `cases.jsonl.gz` sha256 2f95497e…12ec, 9600 rows, committed). Analysis output
`results/m8f/phaseD/m8f_d_analysis.{md,json}` from the frozen analysis script. Development seeds
6501–6530 only. No change to `src/sindy`, defaults, frozen files or harness registries.
**The PDE default α = 0.05 is unchanged.**

## 1. Question

Phase C chose the STLSQ threshold from the true coefficients in every arm. Here the threshold
is chosen without the truth. Does an automatically selected ridge α then beat the fixed default
α = 0.05 for weak-form PDE fits? And is `alpha="auto"` worth offering as an opt-in?

## 2. Design (as preregistered; no amendments)

* Phase C grid unchanged: burgers, heat, KS, λ–ω × 30 seeds × noise {0, 0.1, 1, 5 %} × 5
  feature-scale cells = 2400 cases. Same generators, libraries, windows and noise stream.
* Truth-free procedure, identical in every arm. Each field is split in time into a fitting
  block, a gap of 5 steps (4 for λ–ω), and a later validation block. Weak rows are built
  separately in each block.
* The threshold grid is τ = M·10^(−k/4), k = 0…32, where M = max |least-squares weak
  coefficient| on the fitting block.
* Each candidate is scored by the relative held-out weak residual. Admissible candidates have
  s ≤ s_min(1 + 0.05) + 1e‑8. Among them the rule picks the fewest terms, then the lowest s,
  then the larger τ, then the larger α. The chosen candidate is refitted on the stacked
  fitting-block and validation-block rows. The truth is used only by the evaluator.
* Arms (bold = primary):

| arm | α candidates | (α, τ) candidates per case |
|---|---|---|
| **F** | {0.05} | 33 |
| **A** | {0.05, 1e‑2, 1e‑3, 1e‑4, 1e‑5, 0}, chosen jointly with τ | 198 |
| E (secondary) | {1e‑5} | 33 |
| Z (secondary) | {0} | 33 |

* Primary test: P1 = A − F on exact recovery. Cluster bootstrap CI (10 000) and sign-flip
  p (20 000); clusters are (system, seed), equal weight per system.
* Decision rule: "offer opt-in" requires D1, D2 and D3 to hold.
  * D1: estimate > 0 and p < 0.05.
  * D2: no system is worse than −10 pp (the Phase C heat guard).
  * D3: A's failure rate is at most F's + 1 pp.

## 3. Results

### 3.1 Overall (equal weight over systems)

| arm | exact % [95 % CI] | F1 | mean coef. rel. err | false terms | missed terms | failures | median selection time |
|---|---|---|---|---|---|---|---|
| F α = 0.05 | 48.0 [45.8, 50.0] | 0.759 | 0.037 | 4.42 | 0.05 | 0 / 2400 | 33 ms |
| **A auto** | **66.0** [62.7, 69.0] | **0.853** | 0.033 | **1.34** | 0.03 | 0 / 2400 | 197 ms |
| E α = 1e‑5 | 58.2 [55.5, 60.9] | 0.803 | 0.045 | 3.30 | 0.17 | 0 / 2400 | 34 ms |
| Z α = 0 | 67.2 [64.4, 70.0] | 0.850 | 0.027 | 1.39 | 0.02 | 0 / 2400 | 35 ms |

### 3.2 Contrasts (exact recovery, pp; per system: burgers / heat / ks / λ–ω)

| id | contrast | estimate | 95 % CI | p (sign-flip) | per system | case-level discordant |
|---|---|---|---|---|---|---|
| **P1** | **A − F** | **+18.0** | [+16.2, +19.6] | 5e‑5 | +23.5 / **−7.8** / +25.5 / +30.7 | 504 : 73 |
| S1 | E − F | +10.2 | [+8.6, +11.8] | 5e‑5 | +13.3 / −1.8 / +29.2 / +0.2 | 311 : 66 |
| S2 | Z − F | +19.2 | [+17.3, +21.0] | 5e‑5 | +28.0 / −11.7 / +29.8 / +30.7 | 584 : 123 |
| S3 | A − E | +7.7 | [+6.2, +9.2] | 5e‑5 | +10.2 / −6.0 / −3.7 / +30.5 | 308 : 122 |
| S4 | A − Z | −1.3 | [−2.7, +0.2] | 0.13 | −4.5 / +3.8 / −4.3 / 0.0 | 78 : 108 |

For P1 on the other metrics:

* F1 rose by +0.094 [+0.085, +0.103].
* False terms fell by −3.08 per case [−3.18, −2.98].
* Missed terms changed by −0.015 [−0.035, +0.005] and mean coefficient error by −0.005
  [−0.015, +0.006]. Neither is significant.

### 3.3 A − F by system × noise (exact, pp)

| system | 0 | 0.1 % | 1 % | 5 % |
|---|---|---|---|---|
| burgers | +56.0 | +23.3 | +10.0 | +4.7 |
| heat | −4.0 | −9.3 | −8.0 | −10.0 |
| ks | +24.7 | +26.0 | +28.0 | +23.3 |
| λ–ω | +38.0 | +40.7 | +25.3 | +18.7 |

Heat is the only system where α = 0.05 does better. This matches Phase C: there the ridge
suppresses tiny high-degree columns at small amplitude or small units. The heat loss is −7.8 pp
overall, inside the guard, but it reaches −10.0 pp in the 5 % noise cell.

The gains come from the scale cells where α = 0.05 collapses. Exact recovery for F versus A:

| system | scale cell | F | A |
|---|---|---|---|
| burgers | base | 0 | 63 |
| burgers | u×0.1 | 0 | 25 |
| burgers | (x,t)×0.1 | 0 | 44 |
| KS | u×0.1 | 0 | 64 |
| KS | (x,t)×10 | 1 | 64 |
| λ–ω | u×0.1 | 0 | 97 |
| λ–ω | (x,t)×0.1 | 0 | 57 |

### 3.4 Chosen α, threshold, invariance

* **Chosen α (A):** 0.05 in 1238 of 2400 cases, 0 in 492, 1e‑3 in 242, 1e‑2 in 161, 1e‑4 in
  153 and 1e‑5 in 114. The distribution is similar across noise levels. On ties the rule
  prefers the larger α, so A keeps 0.05 whenever 0.05 is admissible and at least as sparse.
* **Chosen threshold:** the median τ/τ_oracle is ≈ 1.12 in every arm and system. The
  truth-free grid lands just below the smallest true coefficient, as intended.
* **Support invariance across the 5 scale cells:** A 32.1 %, Z 29.2 %, F 16.0 %, E 13.3 %.
* **Overall level:** F with the truth-free threshold reaches 48.0 %, against 58.6 % for the
  same α with the oracle threshold in Phase C. Phase C used different seeds, so this comparison
  is indicative only.

## 4. Preregistered decision and recommendation

| | |
|---|---|
| D1 (A > F, p < 0.05) | **yes** (+18.0 pp, p = 5e‑5) |
| D2 (no system below −10 pp) | **yes** (worst: heat −7.8 pp) |
| D3 (failure rate) | **yes** (0 vs 0) |
| verdict | **offer opt-in** |
| simpler fixed α at least as good | **yes** (Z: S2 +19.2 ≥ P1 +18.0; S4 A − Z −1.3 [−2.7, +0.2]) |

**Recommendation (for the user's decision; no default changed):**

* `alpha="auto"` for weak-form fits meets the preregistered bar as an **opt-in**. It must be
  paired with a held-out-block threshold selection; α selection alone, with a fixed threshold,
  was not tested here.
* A **fixed α = 0 with the same truth-free threshold procedure is statistically
  indistinguishable from auto, at one sixth of the selection cost** (seed-cluster sign-flip test
  p = 0.13; the supplementary case-level sign test on discordant pairs, 78 : 108, gives p = 0.033
  in favour of α = 0, so if anything α = 0 is slightly better; lead note after review). The real
  lever is the
  threshold selection plus a small α, not the α search.
* If something is offered, the simpler and cheaper option is to document or offer the
  held-out threshold selection with `alpha=0` (or a tiny α) for weak-form fits.
  * `alpha="auto"` is defensible as an opt-in, but on this evidence it adds cost (≈ 6×
    selection time) without a measurable gain over α = 0.
  * The one place auto helps over α = 0 is heat (+3.8 pp), where it falls back to α = 0.05. It
    is also the arm that passes the heat guard where Z would not (heat vs F: Z −11.7 pp, which
    would fail the −10 pp guard; A −7.8 pp, which passes).
* The default α = 0.05 stays. Every candidate here still loses some heat recovery, and the
  default change was out of scope.

## 5. Costs

* **Measured run:** 209 s wall on 8 processes, 1648 CPU-s of child CPU time (27.5 CPU-min).
  * Generation: 659 s.
  * Weak rows: 464 s.
  * Selection (including the refit): F 86 s, A 510 s, E 89 s, Z 92 s. A's figure covers its
    six α candidates.
* **Smoke:** 163 CPU-s.
* **Total:** ≈ 0.5 CPU-hours, CPU only, no GPU, no paid compute.

## 6. Limitations

* The tolerance (ρ = 0.05, ε = 1e‑8), the gap, the 4-per-decade grid and the tie order were
  fixed a priori and not tuned. Other choices could change the absolute levels.
* A's tie-break toward larger α makes it conservative, close to the default.
* The study covers the same 4 systems, single trajectories, periodic grids and Gaussian noise
  as Phase C. Heat and KS come from study code, not the frozen registry.
* Scale invariance is still far from 100 %, because the threshold acts on physical
  coefficients whose units differ by term.
* The case-level sign test ignores clustering and is supplementary.
* The study ran as a standalone script rather than through `./h`. This was preregistered,
  because `harness/adapters.yaml` is frozen.
* Development data only; nothing about the sealed sets.

## 7. Records

* Commits on this branch, in order:
  * protocol and freeze: dd28185097
  * smoke note: 465b3fc01f
  * measured run: 66963361da
  * analysis output: acbaa34092
  * report: this commit
* No failed or interrupted measured runs; 0 generator failures; 0 fit failures; no protocol
  amendments.
