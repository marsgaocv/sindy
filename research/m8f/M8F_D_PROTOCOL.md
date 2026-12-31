# M8f Phase D: fixed vs automatically selected weak-form ridge alpha, truth-free threshold — preregistration

Status: **preregistered; frozen before any measured run** (sha256 of this file, the study script
and the analysis script in `research/m8f/M8F_D_FREEZE.json`, committed together). Study id
`m8f-d`. Authority: D-0046 ("PDE alpha study: preregistered, fresh development seeds 6501–6530
(smoke 9907–9909), study code only"). Builds on Phase C (`research/m8f/M8F_C_PROTOCOL.md`,
`M8F_C_REPORT.md`).

Study code: `research/m8f/m8f_d_study.py` (runner) and `research/m8f/m8f_d_analysis.py`
(analysis; reuses the bootstrap and sign-flip helpers of `sindy-bench/tools/q08_analysis.py`).
The runner imports the frozen Phase C script `research/m8f/m8f_c_study.py` read-only for the
generators, truth, libraries, noise model, scale cells and metric function; its sha256 is
recorded in every manifest. **Nothing in `src/sindy`, no default, no frozen protocol or manifest
and no harness registry changes.** The PDE default α = 0.05 is not changed by this study,
whatever the result.

## 1. Question

Phase C compared ridge rules with an **oracle threshold** (½ min |true coefficient|). Its
validation-selected α (arm D) beat α = 0.05 by +6.7 pp exact recovery, but the threshold used
the truth. **When the sparsity threshold is also chosen without ground truth, does selecting α
automatically (jointly with the threshold, on the same held-out block) beat the fixed default
α = 0.05?** The answer decides whether `alpha="auto"` is worth offering as an opt-in for
weak-form PDE fits.

## 2. Data (development only)

Systems, generators, grids, libraries, windows, noise model and the five feature-scale cells
are exactly those of Phase C §3–§4 (burgers and lambda_omega from the registry read-only; heat
exact Fourier; KS ETDRK4; noise {0, 0.1 %, 1 %, 5 %} with the Phase C noise stream
`[seed, noise index, system index, 7]`; scale cells base, amp0.1, amp10, units0.1, units10, with
the truth transformed exactly). **No reduction of the grid** was needed: the expected cost is
about 1 CPU-hour (§8).

Seeds: **6501–6530** (fresh development seeds; never ≥ 10000, never `purpose: test`, nothing
from /home/mars/sindy_private). Smoke: throwaway seeds 9907–9909, not analysed.
Total: 4 systems × 30 seeds × 4 noise × 5 scales = **2400 cases**, 4 arms each.

## 3. Truth-free selection procedure (identical in every arm)

Per case (one training field):

1. **Time split.** n_fit = 61 (burgers, heat, ks; 101 steps) or 49 (lambda_omega; 81 steps), as
   in Phase C. **Fitting block** = time steps [0, n_fit − gap) with gap = 5 (4 for
   lambda_omega); **gap** steps unused; **validation block** = steps [n_fit, end) (40 / 32 steps).
   Weak rows are built separately in each block with the Phase C library (200 windows in the
   fitting block, 100 in the validation block, seed 0), so no test-function window crosses a
   block boundary or the gap.
2. **Threshold grid (data-scaled).** ξ_LS = least-squares (α = 0, no threshold) weak coefficients
   on the fitting block; M = max |ξ_LS| over all terms and equations. Candidates
   τ_k = M · 10^(−k/4), k = 0 … 32 (33 values, 8 decades, 4 per decade).
3. **Candidate fits.** For each candidate (α, τ) of the arm, `STLSQ(threshold=τ, alpha=α,
   max_iter=20, unbias=True)` on the fitting-block rows.
4. **Validation loss.** Relative held-out weak residual s = ‖Y_v − Θ_v Ξ‖²_F / ‖Y_v‖²_F on the
   validation block. Justification: it is the weak-form analogue of held-out derivative error,
   needs no numerical differentiation of noisy data, and is what Phase C's arm D used.
5. **Rule (tolerance / fewest terms).** Admissible = candidates with s ≤ s_min · (1 + ρ) + ε,
   ρ = 0.05, ε = 1e-8 (s_min over the arm's own candidates). Choose the admissible candidate with
   the fewest nonzero coefficients; ties → lowest s, then larger τ, then larger α. Non-finite
   fits get s = ∞.
6. **Refit** `STLSQ(τ*, α*)` on the stacked fitting-block and validation-block rows (the gap is
   not used). This refit is the reported model.

Ground truth enters only the evaluator (metrics and the descriptive τ / τ_oracle ratio).
ρ, ε, the gap, the grid and the tie order were fixed before any fit of this study and are not
tuned.

## 4. Arms

| arm | α candidates | (α, τ) candidates per case | role |
|---|---|---|---|
| **F_fixed0.05** | {0.05} (package default) | 33 | baseline |
| **A_auto** | {0.05, 1e-2, 1e-3, 1e-4, 1e-5, 0}, chosen jointly with τ | 198 | candidate (`alpha="auto"`) |
| E_fixed1e-5 | {1e-5} (guide value) | 33 | secondary, descriptive |
| Z_fixed0 | {0} (Phase C flagged α = 0) | 33 | secondary, descriptive |

The candidate fits of F, E and Z are subsets of A's (same rows, same τ grid); they are computed
once per case. Candidate budget accounting: each row records `n_candidates`; selection time per
arm `t_sel_s` = τ-grid derivation + the arm's own candidate fit times + selection + refit
(shared row-building time `t_rows_s` reported separately). A uses 6× F's candidate budget.

## 5. Metrics (per case and arm)

Over all equations: exact support recovery (FP = FN = 0); TP, FP (false terms), FN (missed
terms); precision, recall, F1; coefficient relative error per true term (missed → 1) → mean and
max; number of terms; status. A failure (exception in rows, grid or selection, or non-finite
coefficients) counts as not exact, F1 0, coefficient error 1, all true terms missed; failure
rate is over all cases. Also chosen α, τ, τ / τ_oracle (evaluator side), validation scores,
wall times.

## 6. Statistics

Unit: case, paired across arms; cluster = (system, seed). Per cluster, mean over its 20 cells;
overall = equal-weight mean over systems of per-system cluster means. 95 % percentile CI:
stratified cluster bootstrap (10 000 replicates); p: two-sided sign-flip permutation test on
paired cluster differences (20 000 draws); analysis rng seed 20261231. Supplementary: exact
two-sided binomial sign test on case-level discordant pairs.

**Primary (single contrast, level 0.05):** P1 = A_auto − F_fixed0.05 on exact recovery.
Secondary, descriptive (no multiplicity claim): P1 on F1, mean coefficient error, false and
missed terms; S1 E − F, S2 Z − F, S3 A − E, S4 A − Z on exact recovery (plus ΔF1, Δcoef err).
Descriptive tables: per system × noise and system × scale for every arm and metric; A − F per
system × noise; support invariance across scale cells; chosen-α distribution (overall, by
system, by noise); median τ/τ_oracle; costs.

## 7. Decision rule (stated in advance)

* D1: P1 estimate > 0 and sign-flip p < 0.05.
* D2 (heat guard, Phase C R3 margin): no system has a per-system mean A − F below −10 pp.
* D3: A's failure rate ≤ F's + 1 pp.

**"Offer opt-in"** if D1–D3 hold: recommend `alpha="auto"` (this procedure) as an opt-in for
weak-form fits; the default stays 0.05. **"No: worse than fixed"** if the P1 CI upper bound is
< 0. **"Not shown"** otherwise: do not offer; document only. If a simpler fixed α (S1 or S2) is
at least as good as A against F, the report says so (descriptive; it cannot change the verdict
or the default).

## 8. Execution, records, deviations

* Run: `python research/m8f/m8f_d_study.py run --seeds 6501-6530 --workers 8 --out
  results/m8f/phaseD/<run id>`; CPU only, ≤ 8 worker processes, one BLAS thread each, no GPU.
  Output: `manifest.json` (commit, dirty flag, sha256 of protocol, script and the Phase C script,
  host, versions, wall and child CPU time) and `cases.jsonl.gz` (every case and arm, including
  failures; checksum in the manifest). Committed if < 10 MB, otherwise kept out of git with its
  sha256 recorded.
* Analysis: `python research/m8f/m8f_d_analysis.py results/m8f/phaseD/<run id>` →
  `results/m8f/phaseD/m8f_d_analysis.{json,md}`.
* **Deviation from the `./h` rule (AGENTS.md)**, as in Phase C: a new adapter would require
  editing `harness/adapters.yaml`, which stays frozen. Standalone script with its own run
  directory and manifest; reads no private data.
* Smoke on seeds 9907–9909 after the freeze, only to check the pipeline and the cost; recorded in
  a smoke note; not analysed. Any bug fix after the freeze is a dated amendment below, with a new
  freeze file; failed or interrupted runs are kept.
* Expected cost: ~1 CPU-hour (Phase C weak rows ≈ 1600 CPU-s for three builds per cell,
  generation ≈ 1100 CPU-s, ≈ 2 ms per STLSQ fit × ~200 fits × 2400 cases ≈ 1000 CPU-s), well
  under the 3 CPU-hour budget.

## Amendments

(none)
