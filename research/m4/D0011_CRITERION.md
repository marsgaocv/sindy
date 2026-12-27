# D-0011 acceptance criterion (experiment m4-d0011, condition (2) of D-0013)

Status: **fixed before measurement** (written 2026-12-27 before `research/m4/d0011_verify.py` was
run for the first time). Later edits may only add clarifications marked *[post-hoc]*; thresholds
below are not changed after results are seen. Code under test: `sindy.optimizers._solve_block`
at commit 02ed4f4 (identical `_solve_block`/`_gram`/`lstsq_svd` in the main checkout at the time).

## Objects
For a block (Θ_S ∈ R^{N×k} as stored in float64, y, α ≥ 0 as float64):
- *Computed*: `lam` = `eigvalsh(G_S)` with G_S the sub-block of the cached float Gram matrix
  (exactly as `_solve_block` computes it); the path taken (`gram-cholesky` or `svd`); the reported
  rank r̂ and cond ĉ; the Cholesky-path solution x_C (when taken, or computed hypothetically for
  information when not) and the SVD-path solution x_S (`_solve_block(..., gram=None)`).
- *Exact* (from the stored floats, no rounding): G* = Θ_Sᵀ Θ_S and b* = Θ_Sᵀ y as exact dyadic
  rationals (TwoProduct splitting + iterated `math.fsum` until the remainder is exactly zero);
  exact rank r* (fraction-free elimination of G*, rank G* = rank Θ_S); exact eigenvalue brackets
  of G* via Sylvester inertia of G* − μI (signs of leading principal minors in exact integer
  arithmetic), bisected to relative width ≤ 1e-14 and refined further whenever a gate comparison
  is undecided; κ*_Θ = sqrt(λ*_max/λ*_min) = cond(Θ_S); κ*_R = (λ*_max+α)/(λ*_min+α) =
  cond(G_S+αI); x* = exact rational solution of (G*+αI)x = b* (defined for α > 0 or r* = k).
- e_C = ‖x_C − x*‖/‖x*‖, e_S = ‖x_S − x*‖/‖x*‖. eps = 2^-52.
- τ = eps·max(N,k) (the SVD path's rcond); exact ε-rank r*_τ = #{i: σ*_i > τ σ*_1}.
- Eigenvalue uncertainty radius (a priori, computable from computed quantities):
  `E = γ_N · tr(Ĝ_S) + 4k·eps·λ̂_max`, γ_N = N·eps/(1 − N·eps).
  Justification: forming G in any summation order gives |ΔG| ≤ γ_N |Θ_S|ᵀ|Θ_S|, so
  ‖ΔG‖₂ ≤ ‖ΔG‖_F ≤ γ_N ‖|Θ_S|ᵀ|Θ_S|‖_F ≤ γ_N tr(|Θ_S|ᵀ|Θ_S|) = γ_N tr(G_S) (PSD: ‖M‖_F ≤ tr M);
  `eigvalsh` is backward stable with error ≲ p(k)·eps·‖G‖ (p(k) = 4k assumed). By Weyl,
  |λ̂_i − λ*_i| ≤ E.
- Uncertain region U: a block is *uncertain* if either gate comparison cannot be decided from
  lam ± E, i.e. if
  (λ̂_min − E) < RANK_CERT·(λ̂_max + E) and (λ̂_min + E) ≥ RANK_CERT·(λ̂_max − E), or
  (λ̂_max + E + α) > GRAM_COND_MAX·(λ̂_min − E + α) and (λ̂_max − E + α) ≤ GRAM_COND_MAX·(λ̂_min + E + α).

## Criteria (all are pass/fail unless marked informative)
**A. Soundness of the rank certificate** (hard, zero tolerance on count). For every block that
takes `gram-cholesky`:
- A1: r* = k (exact rank from Θ_S itself).
- A2: κ*_Θ ≤ 1.01·10⁴ (the documented claim "cond(Θ_S) ≤ 1e4", with 1% allowance for the
  eigenvalue error the code comment itself states).

**B. Accuracy of the Cholesky path** (hard). For every `gram-cholesky` block with x* defined:
- B1: e_C ≤ max(10·e_S, 10·(k + √N)·eps·κ*_R). Justification: normal-equation forward error is
  ≈ κ*_R·(‖ΔG‖/‖G+αI‖ + backward error of Cholesky); with blocked/pairwise BLAS summation the
  formation error is typically ~√N·eps (not the worst-case N·eps), Cholesky adds ~k·eps; factor 10
  slack. The first branch accepts any case where the SVD path is no better than 10× e_C.
- B2: e_C ≤ 1e-8 (absolute ceiling; D-0011 claimed ~eps·1e6 ≈ 2e-10 typical, this is 45× that).
- Informative: e_C/e_S and e_C/(eps·κ*_R) distributions; hypothetical e_C for SVD-path blocks.

**C. Diagnostics from the unregularized design** (hard).
- C1 (Cholesky path): r̂ = k and |ĉ/κ*_Θ − 1| ≤ 0.01.
- C2 (SVD path): r̂ = r*_τ, *excused* (counted separately, not a failure) only if some exact
  σ*_i/σ*_1 lies in the ambiguity band [τ/100, 100τ].
- C3 (SVD path): if κ*_Θ ≤ 1e8, |ĉ/κ*_Θ − 1| ≤ 0.01; if κ*_Θ > 1e8 (including r* < k), ĉ ≥ 1e6
  (never falsely reassuring).
- C4: r̂ and ĉ do not depend on α: for every block, the reported rank/cond of the same block at
  α and at α = 0 are identical when the same path is taken (they are computed from Θ_S / G_S only),
  and each satisfies C1–C3 against the unregularized κ*_Θ when the path differs.

**D. Uncertainty → SVD** (hard).
- D1 (outcome): no `gram-cholesky` block fails the gate in exact arithmetic, i.e. every Cholesky
  block has λ*_min ≥ RANK_CERT·λ*_max and λ*_max + α ≤ GRAM_COND_MAX·(λ*_min + α) (no slack).
- D2 (procedure): no `gram-cholesky` block lies in U. (D2 ⇒ D1 whenever E is a valid bound; D2 is
  the operational form of the lead's condition (4).)
- Informative: number of SVD-path blocks in U (conservative decisions are allowed).

**E. End to end** (hard). On the adversarial fit set, STLSQ with the cached Gram (production)
vs an SVD-only reference (`_gram` patched to return None, as in a003) must give identical
supports. A difference is *explained* (and then not a failure) only if, at the first iteration
where the supports diverge, every differing (term, target) has |(|ξ_ref| − thr)| ≤ 10·max|ξ_gram −
ξ_ref| at that iteration (a genuine knife-edge threshold tie). Status consistency: `rank_deficient`
equals any(rank < n_columns), and with supports equal the coefficients agree to ≤ 1e-6 relative
(informative ceiling, reported).

**Positive control** (informative, not pass/fail): well-conditioned random blocks must take the
Cholesky path (≥ 95%), otherwise the gate is vacuous and the verification uninformative.

## Verdict rule
D-0011 (as implemented) **meets** the criterion iff A1, A2, B1, B2, C1–C4, D1, D2 and E have zero
unexplained violations over all families. Any violation is reported with a minimal reproducer; no
change to `src/` is made by this experiment. If D2 fails but A–C, D1 and E pass, the verdict is
"not met (procedural)": the fast path is numerically safe on the tested set but does not implement
the lead's "SVD whenever uncertain" rule, and a margin is proposed (`research/m4/d0011_proposed_gate.py`).

## Families (minimum)
F1 p01(b) exact reproduction (500 blocks, seeds 0..499, N=100, α=0.05), plus the same blocks at α=0.
F2 exact linear dependence (integer-valued data so the dependence is exact in float; duplicates;
power-of-two multiples), α ∈ {0, 1e-6, 0.05, 1}.
F3 near dependence: cond(Θ_S) on logspace(2,10) and knife-edge sweeps at the certificate threshold
1e4 (α = 0.05) and at the α = 0 accuracy threshold cond(G) = 1e6 (cond(Θ) = 1e3), δ down to 1e-9.
F4 duplicated columns (Polynomial + Identity pattern), whole library and random sub-supports.
F5 badly scaled columns (norms 1e-8..1e8, and milder spans around the threshold).
F6 polynomial libraries on narrow-range states (Vandermonde), degrees 3–5.
F7 large N (1e5–1e6) incl. offset columns where formation error matters.
F8 tiny α (1e-12..1e-6).
F9 constant + nearly-constant columns.
F10 N close to k (N = k, k+1, k+2) and N < k.
F11 positive control (well-conditioned).
F12 *[added after run 1, before run 2; no threshold changed]* N = 1e7 at the accuracy edge (B2 extrapolation).
